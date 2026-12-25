"""Run the stock two-seed pipeline and verify the extracted bundle (default limit 210 s)."""
from time import monotonic, sleep
START = monotonic()
import csv
import ctypes
import fnmatch
import glob
from hashlib import sha256
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import signal
from statistics import mean, pstdev
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import zipfile

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
TAG = "m5_pipeline_smoke"
RUN = ROOT/"runs"/TAG
BUNDLE = RUN.with_name(TAG+"_bundle.tar.gz")
MANIFEST = "SERVER_RUN_MANIFEST.json"
SEEDS = (42,43)
LIMIT = int(os.environ.get("M5_SMOKE_TIMEOUT_S","210"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def protected():
    paths = [ROOT/(name+".py") for name in ("env_wrapper","armed_backend","heuristic_policy",
             "evaluate_all","verify_algorithm","demo_sentry","smoke_m1","smoke_m2","smoke_m3","smoke_m4")]
    paths.extend([REPO/"simulation/target/release/rmuc-sim",REPO/"rmuc_arena/sdk.py"])
    for folder in ("m3a_180s_seed42","m4_demo_smoke"):
        files = [p for p in (ROOT/"runs"/folder).rglob("*") if p.is_file()]
        assert files, folder
        paths.extend(files)
    assert not any(p.is_dir() for p in ROOT.glob("tmp*")), "orphan dependency directory"
    return {str(p.relative_to(REPO)):digest(p) for p in paths}


def context_files():
    # Expand only this file's positive globs. A single * stays within a path segment.
    rules = (ROOT/"Dockerfile.dockerignore").read_text().splitlines()
    assert rules[0] == "*"
    files = set()
    for pattern in rules[1:]:
        if pattern.startswith("!"):
            files.update(s for s in glob.iglob(pattern[1:],root_dir=REPO,recursive=True,include_hidden=True)
                         if (REPO/s).is_file())
        else:
            files = {s for s in files if not fnmatch.fnmatchcase(s,pattern)}
    return files


def static_checks():
    text = (ROOT/"Dockerfile").read_text()
    stages = [line for line in text.splitlines() if line.startswith("FROM ")]
    assert stages == ["FROM ${RUST_IMAGE} AS sim-builder","FROM ${PYTHON_IMAGE}"]
    args = {"RUST_IMAGE":"rust:1-bookworm","PYTHON_IMAGE":"python:3.12-slim-bookworm",
            "APT_MIRROR":'""',"CRATES_MIRROR":'""',"PIP_INDEX_URL":'""',
            "PYTORCH_CPU_INDEX_URL":"https://download.pytorch.org/whl/cpu"}
    for key,value in args.items():
        assert f"ARG {key}={value}" in text.splitlines(),key
    for token in ("COPY config/","CARGO_REGISTRIES_CRATES_IO_PROTOCOL=sparse","[source.crates-io]",
                  'sparse+${CRATES_MIRROR%/}/','${APT_MIRROR%/}', 'debian.sources',
                  "cargo build --locked --release --manifest-path simulation/Cargo.toml --bin rmuc-sim",
                  "COPY --from=sim-builder","/app/simulation/target/release/rmuc-sim","libtbbmalloc2",
                  "procps","ca-certificates",'torch --index-url "$PYTORCH_CPU_INDEX_URL"',
                  '-i "$PIP_INDEX_URL"',"-r sentry_rl_ppo/requirements.txt","torch.version.cuda is None",
                  "HOME=/tmp","XDG_CACHE_HOME=/tmp/.cache","TMPDIR=/tmp","MPLCONFIGDIR=/tmp/mpl",
                  "COPY --chmod=0644 sentry_decision_ws/config/rl_action_points/active.json",
                  "mkdir -p /app/sentry_rl_ppo/runs && chmod 1777 /app/sentry_rl_ppo/runs",
                  'ENTRYPOINT ["bash", "sentry_rl_ppo/run_server_pipeline.sh"]'):
        assert token in text,token
    assert (ROOT/"requirements.txt").read_text().splitlines() == [
        "gymnasium==1.2.2","stable-baselines3==2.9.2","sb3-contrib==2.9.2","numpy>=2.0,<3",
        "matplotlib>=3.9,<4","pyyaml>=6.0,<7","orjson>=3.10,<4"]
    assert {".cache/","tmp*/","__pycache__/","*.py[co]","runs/"} <= set((ROOT/".gitignore").read_text().splitlines())
    guide = (ROOT/"README.md").read_text()
    for s in ("git add sentry_rl_ppo/ INDEPENDENT_PROJECT_REVIEW.md","--mode smoke","--mode formal",
              "docker build","nohup","_bundle.tar.gz","demo_replay.html","demo_sentry.py",
              "visual_before_after.png","untrained_step0.zip","40,320","evaluation_420s/",
              "untrained_step0_420s","masked_random_420s","heuristic_420s","trained_420s",
              "--duration 180 --total-timesteps 30720","Core Ultra 7 270K Plus","24 物理核",
              "--n-envs 16 --duration 420","--total-timesteps 53760","53,760","80,640","1,344",
              "20 Hz","19,740,000","274.17","MiB","端到端","explained_variance","entropy",
              "DOCKER_BUILDKIT=1","docker save","gzip","docker load -i","git clone","--build-arg",
              '--user "${HOST_UID}:${HOST_GID}"',"--init","--shm-size=2g","--tmpfs /tmp:rw,nosuid,size=4g",
              "--pids-limit=4096","--ulimit nofile=65536:65536","systemd-inhibit","docker wait",
              "docker logs -f","docker stats","docker pause","docker unpause","docker stop -t 15",
              "docker rm","docker image rm","排障速查","PermissionError","overlay2","ToDesk","--n-envs 12"):
        assert s in guide,s
    blocks = guide.split("```bash\n")[1:]
    for block in blocks:
        subprocess.run(["bash","-n"],input=block.split("```",1)[0],text=True,check=True)
    print(f"Dockerfile/README PASS stages=2 mirror_args=6 cpu_only=ok nonroot=ok offline=ok bash_blocks={len(blocks)}")
    assert os.access(ROOT/"run_server_pipeline.sh",os.X_OK)
    subprocess.run(["bash","-n",str(ROOT/"run_server_pipeline.sh")],check=True)
    files = context_files()
    required = {"config/rules.json","config/battle_settings.json","simulation/Cargo.toml","simulation/Cargo.lock",
                "simulation/nav_lab.rs","simulation/src/lib.rs","simulation/src/season2027.rs","rmuc_arena/sdk.py",
                "examples/claude_opus55_xhigh_2027_team/strategy.py","sentry_decision_ws/rl_foundation/src/sentry_rl/decision.py",
                "sentry_decision_ws/src/sentry_arena/backend/mapping.py","sentry_decision_ws/config/rl_action_points/active.json",
                "sentry_rl_ppo/train_ppo.py","sentry_rl_ppo/config/action_points_armed_v1.json",
                "sentry_rl_ppo/run_server_pipeline.sh","sentry_rl_ppo/requirements.txt","sentry_rl_ppo/Dockerfile",
                "sentry_rl_ppo/plot_visual_comparison.py"}
    required.update(("simulation/src/main.rs","rmuc_arena/engine.py","rmuc_arena/runner.py","rmuc_arena/worker.py",
                     "sentry_decision_ws/rl_foundation/src/sentry_rl/config/policy_v1.json",
                     "sentry_decision_ws/rl_foundation/src/sentry_rl/battle_backend.py",
                     "sentry_decision_ws/rl_foundation/src/sentry_rl/reward_v1.py"))
    required.update("sentry_rl_ppo/"+name+".py" for name in ("env_wrapper","armed_backend","heuristic_policy",
                    "evaluate_all","demo_sentry","verify_algorithm","smoke_m3"))
    assert required <= files,required-files
    assert len((ROOT/"plot_visual_comparison.py").read_text().splitlines()) < 140
    excluded = ("node_modules/",".venv/","simulation/target/","sentry_rl_ppo/.cache/","sentry_rl_ppo/runs/",
                "sentry_rl_ppo/tmp",".git/")
    assert not any(s.startswith(excluded) or set(Path(s).parts) & {".venv",".cache","runs","__pycache__"}
                   or s.endswith((".pyc",".pyo")) for s in files)
    total = sum((REPO/f).stat().st_size for f in files)
    assert total < 25*2**20,total
    print(f"Docker static PASS files={len(files)} bytes={total} context={total/2**20:.4f} MiB required=ok excluded=ok")
    hidden = [f"sentry_rl_ppo/{name}" for name in (".cache/","runs/","tmp_test/")]
    visible = [f"sentry_rl_ppo/{name}" for name in ("Dockerfile","run_server_pipeline.sh","train_ppo.py")]
    ignored = subprocess.check_output(["git","check-ignore","--no-index",*hidden,*visible],text=True,cwd=REPO)
    assert set(ignored.splitlines())==set(hidden)
    print("git check-ignore PASS ignored=.cache/,runs/,tmp_test/ visible=Dockerfile,run_server_pipeline.sh,train_ppo.py")


def rollout_checks():
    from unittest.mock import patch
    from sentry_rl_ppo.train_ppo import RESERVED, VALIDATION, auto_envs, formal_rollout, parse_args
    budget = 40320
    expected = {2:(84,84),4:(84,112),6:(84,126),8:(84,112),10:(84,120),12:(84,126),14:(84,98),16:(84,112)}
    legacy = {2:(64,128),4:(64,128),6:(64,128),8:(64,128),10:(48,96),12:(48,96),14:(32,112),16:(32,128)}
    print("formal 420s budget=40320 CPU envs steps batch rollout updates interval validations sampled_steps")
    with patch.object(Path,"is_file",return_value=False):
        for cpu in (4,8,12,16,20,24,28,32,64,128):
            with patch.object(os,"cpu_count",return_value=cpu), patch.object(os,"sched_getaffinity",return_value=range(cpu)):
                n = auto_envs()
            assert n == min(16,cpu//2)
            steps,batch = formal_rollout(n,420)
            size = n*steps
            rounds = math.ceil(budget/size)
            interval = max(2,rounds//10)
            validations = math.ceil(rounds/interval)  # Includes the final update, excludes step 0.
            assert (steps,batch) == expected[n] and size%batch==0 and rounds>=30
            assert 10 <= validations <= 12
            assert formal_rollout(n,180) == legacy[n]
            print("formal",cpu,n,steps,batch,size,rounds,interval,validations,rounds*size)
    for n in range(1,65):
        steps,batch = formal_rollout(n)
        assert steps==84 and n*steps % batch == 0 and 42 <= batch <= 128 and n*steps >= 2*batch
        old_steps,old_batch = formal_rollout(n,180)
        assert n*old_steps % old_batch == 0 and 1 < old_batch <= 128
    defaults = parse_args([])
    assert (defaults.n_envs,defaults.n_steps,defaults.batch_size) == (6,64,128)
    assert parse_args(["--n-envs","32"]).n_envs == 32
    assert tuple(VALIDATION) == tuple(range(2001,2007))
    assert set(RESERVED) == set(VALIDATION) | set(range(10001,10501))
    print("formal PASS auto_cap=16 explicit_envs=32 exact_batches=1..64 legacy_180s=ok CLI_defaults=ok")
    from types import SimpleNamespace
    from sentry_rl_ppo.env_wrapper import SentryTrainingWrapper
    args = parse_args(["--n-envs","16","--duration","420"])
    steps,batch = formal_rollout(args.n_envs,args.duration)
    size = steps*args.n_envs
    assert (steps,batch,size,args.n_epochs,args.device) == (84,112,1344,10,"cpu")
    print("nuc2 CPU=24 explicit_envs=16 steps=84 batch=112 rollout=1344")
    for budget,rounds,gradients,interval in ((40320,30,3600,3),(53760,40,4800,4),(80640,60,7200,6)):
        assert divmod(budget,size) == (rounds,0) and size % batch == 0
        assert rounds * (size//batch) * args.n_epochs == gradients
        assert max(2,rounds//10) == interval and divmod(rounds,interval) == (10,0)
        print(f"budget={budget} updates={rounds} gradients={gradients} interval={interval} validations=10 PASS")
    # Exercise the actual reset/skip logic without launching a physical match.
    stub = SimpleNamespace(excluded_seeds=RESERVED, env=SimpleNamespace(reset=lambda **kw: (None,{})),
                           session=SimpleNamespace(_engine=SimpleNamespace(_battle=None)), _features=lambda:None)
    for base in (42,43,44):
        workers = []
        for i in range(16):
            seeds = []
            for j in range(60):
                SentryTrainingWrapper.reset(stub,seed=base+1000*i if j==0 else None)
                seeds.append(stub.episode_seed)
            assert set(seeds).isdisjoint(RESERVED)
            workers.append(seeds)
        assert len(set().union(*workers)) == 16*60
        assert workers[10] == list(range(10501,10561)) and workers[10][-1] < workers[11][0] == 11000+base
    print("seeds PASS bases=42,43,44 workers=16 games_each=60 validation=2001..2006 reserved_test=10001..10500 "
          "seed42 worker10=10042->10501..10560 worker11=11042")


def pipeline():
    if RUN.parent.is_symlink() or any(os.path.lexists(p) for p in (RUN,BUNDLE)):
        raise FileExistsError("Refusing to replace pre-existing smoke output")
    cmd = ["bash","sentry_rl_ppo/run_server_pipeline.sh","--mode","smoke","--output-tag",TAG]
    print("running"," ".join(cmd),flush=True)
    with subprocess.Popen(cmd,cwd=REPO,env=dict(os.environ,SENTRY_PYTHON=sys.executable),start_new_session=True) as p:
        try:
            if p.wait(timeout=LIMIT-4-(monotonic()-START)):
                raise subprocess.CalledProcessError(p.returncode,cmd)
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGINT)
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGKILL)
                    p.wait()


def rows(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def verify(base):
    from PIL import Image
    import torch
    from sentry_rl_ppo.plot_visual_comparison import read_demo
    manifest = json.loads((base/MANIFEST).read_text())
    assert manifest["mode"] == "smoke" and manifest["seeds"] == list(SEEDS)
    assert manifest["git_commit"] == subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip()
    assert all(manifest[k] for k in ("cpu_count","python","torch","stable_baselines3","elapsed_s"))
    assert manifest["test_seeds"] == [10001,10002,10003,10004]
    assert [manifest[k] for k in ("duration","total_timesteps","n_envs","n_steps","batch_size",
                                  "updates","eval_every_rollouts")] == [30,48,4,6,12,2,2]
    assert (base/MANIFEST).read_bytes() == (RUN/MANIFEST).read_bytes()
    for folder in (base,RUN):
        files = {str(p.relative_to(folder)):digest(p) for p in folder.rglob("*")
                 if p.is_file() and p != folder/MANIFEST}
        assert files == manifest["files"]
    scores, initial = {}, {}
    for seed in SEEDS:
        run = base/f"seed_{seed}"
        header,*log = json.loads((run/"training_log.json").read_text())
        cfg = header["config"]
        assert cfg["no_baselines"] and not header["baselines"] and cfg["seed"] == seed
        assert [cfg[k] for k in ("duration","n_envs","n_steps","batch_size","eval_every_rollouts")] == [30,4,6,12,2]
        assert [r["steps"] for r in log] == [24,48] and len(header["feature_names"])==51
        assert [v["seed"] for v in log[-1]["validation"]] == list(range(2001,2007))
        assert all(math.isfinite(r[k]) for r in log for k in ("entropy","explained_variance"))
        for name in ("untrained_step0","best","best_shaped","best_v1","final"):
            with zipfile.ZipFile(run/(name+".zip")) as z:
                saved = json.loads(z.read("data"))
                assert z.testzip() is None and saved["seed"] == seed
                assert saved["num_timesteps"] == (0 if name=="untrained_step0" else 48)
                if name in ("untrained_step0","best"):
                    with z.open("policy.pth") as f:
                        weights = torch.load(f,map_location="cpu",weights_only=True)["action_net.weight"]
                    assert weights.shape == (12,128) and torch.isfinite(weights).all()
                    if name == "untrained_step0":
                        initial[seed] = weights
                    else:
                        assert not torch.equal(initial[seed],weights)
        print(f"seed_{seed}/untrained_step0.zip PASS num_timesteps=0 policy_weights=valid updated=True")
        assert digest(run/"best.zip") == digest(run/"best_shaped.zip")
        scores[f"seed_{seed}/best.zip"] = log[-1]["eval_v1"]
    assert not torch.equal(*initial.values())
    best = max(scores,key=scores.get)
    assert manifest["best_model"] == best and manifest["best_eval_v1"] == scores[best]
    print(f"bundle PASS bytes={BUNDLE.stat().st_size} SHA-256={len(files)}/{len(files)} manifest=identical best={best}")
    evaluation = base/"evaluation_30s"
    summary = rows(evaluation/"evaluation_summary.csv")
    for policy in ("best","untrained_step0"):
        group = [r for r in summary if r["policy"]==policy]
        by_seed = {int(r["train_seed"]):float(r["reward_v1_mean"]) for r in group if r["scope"]=="test_episodes"}
        assert set(by_seed)==set(SEEDS)
        aggregate, = [r for r in group if r["scope"]=="training_seeds"]
        assert int(aggregate["n"])==2 and math.isclose(float(aggregate["reward_v1_mean"]),mean(by_seed.values()))
        assert math.isclose(float(aggregate["reward_v1_std"]),pstdev(by_seed.values()),abs_tol=1e-12)
    episodes = rows(evaluation/"per_episode_details.csv")
    assert len(episodes)==24 and {int(r["test_seed"]) for r in episodes} == set(range(10001,10005))
    probes = rows(evaluation/"counterfactual_hp_probe.csv")
    assert len(probes)==16 and {(int(r["train_seed"]),r["scenario"],float(r["self_hp_ratio"])) for r in probes} == {
        (s,q,h) for s in SEEDS for q in ("full","nonfull") for h in (1.,.5,.3,.15)}
    print("evaluation PASS train_seed=42,43 scope=training_seeds mean/SD=ok games=24 probe_rows=16")
    images = [evaluation/name for name in ("training_curves.png","evaluation_comparison.png","visual_before_after.png")]
    step0 = str(Path(best).with_name("untrained_step0.zip"))
    assert len(list((base/"demos").iterdir())) == 4
    for label,model in (("untrained_step0",step0),("masked_random",None),("heuristic",None),("trained",best)):
        demo = base/"demos"/f"{label}_30s"
        trace,_,xy,times,_,source = read_demo(demo)
        meta = trace["meta"]
        assert len(trace["steps"])==6 and (meta["seed"],meta["team"],meta["duration"])==(10001,"red",30)
        assert len(trace["action_points"])==11 and "M04" not in trace["action_points"]
        assert source=="frames" and xy.shape==(301,2) and times[-1]==30
        if model:
            assert meta["sha256"]==files[model] and meta["training_steps"]==(0 if model==step0 else 48)
        else:
            assert meta["policy"]==label and meta["sha256"] is None
        html = (demo/"demo_replay.html").read_text()
        assert len(html)>20000 and 'id="replay-data"' in html and "http://" not in html and "https://" not in html
        images.append(demo/"demo_summary.png")
        print(f"demo PASS {demo.name} seed=10001 steps=6 frames={len(xy)} offline=True source={model or label}")
    for path in images:
        with Image.open(path) as image:
            assert image.format=="PNG" and image.width>=1000
            if path.name=="visual_before_after.png":
                assert image.width>=1400 and all(abs(d-180)<.1 for d in image.info["dpi"])
            image.verify()
        print(path.relative_to(base),f"PASS {image.width}x{image.height} bytes={path.stat().st_size}")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    if not 5 <= LIMIT <= 220:
        raise ValueError("Invalid smoke timeout")
    # Adopt any leaked grandchildren (including detached policy workers) for the /proc check.
    if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0:  # Linux PR_SET_CHILD_SUBREAPER
        raise OSError("Cannot supervise descendants")
    before = protected()
    plot_hash = digest(ROOT/"plot_visual_comparison.py")
    print(f"protected SHA-256 before={len(before)} orphan_tmp=0 limit_s={LIMIT}")
    static_checks()
    rollout_checks()
    pipeline()
    assert 0 < BUNDLE.stat().st_size < 10*2**20
    with TemporaryDirectory(dir=ROOT/".cache") as tmp:
        with tarfile.open(BUNDLE,"r:gz") as archive:
            assert all(m.isdir() or m.isfile() for m in archive)
            archive.extractall(tmp,filter="data")
        assert list(Path(tmp).iterdir())==[Path(tmp)/TAG]
        verify(Path(tmp)/TAG)
    shutil.rmtree(RUN)
    BUNDLE.unlink()
    assert not RUN.exists() and not BUNDLE.exists()
    after = protected()
    assert before==after,[p for p in before.keys()|after.keys() if before.get(p)!=after.get(p)]
    assert digest(ROOT/"plot_visual_comparison.py") == plot_hash
    # A process can exit just after its parent. Reap terminated descendants, never hide live ones.
    deadline = min(START+LIMIT-0.25,monotonic()+1)
    while monotonic() < deadline:
        try:
            if os.waitpid(-1,os.WNOHANG)[0] == 0:
                sleep(.02)
        except ChildProcessError:
            break
    assert not mp.active_children() and not any(p.read_text().strip() for p in Path("/proc/self/task").glob("*/children"))
    elapsed = monotonic()-START
    assert elapsed < LIMIT
    print(f"M5 PASS protected={len(before)}/{len(before)} SHA-256 unchanged plot_unchanged=True tmp=0 smoke_removed=True "
          f"elapsed_s={elapsed:.3f} children=0")


if __name__ == "__main__":
    main()
