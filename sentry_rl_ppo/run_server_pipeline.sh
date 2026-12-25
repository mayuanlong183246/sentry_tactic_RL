#!/usr/bin/env bash
# The container and native Linux hosts run exactly the same entry points.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${SENTRY_PYTHON:-python3}
if [[ -z ${SENTRY_PYTHON:-} && -x .venv/bin/python ]]; then PYTHON="$PWD/.venv/bin/python"; fi
export PYTHONPATH="$PWD:$PWD/sentry_decision_ws/rl_foundation/src:$PWD/sentry_decision_ws/src/sentry_arena"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="${TMPDIR:-$PWD/sentry_rl_ppo/.cache}" MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-$TMPDIR/mpl}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
arch=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("MULTIARCH") or "")')
for prefix in "/usr/lib/$arch" "/lib/$arch" /usr/lib64 /lib64 /usr/lib /usr/local/lib; do
    proxy="$prefix/libtbbmalloc_proxy.so.2"
    if [[ -f "$proxy" ]]; then
        if [[ ":${LD_PRELOAD:-}:" != *":$proxy:"* ]]; then
            export LD_PRELOAD="$proxy${LD_PRELOAD:+:$LD_PRELOAD}"
        fi
        break
    fi
done

# Standard library only until the optional dependency installation finishes.
exec "$PYTHON" -u - "$@" <<'PY'
import argparse
import gc
import hashlib
import json
import multiprocessing as mp
import os
import platform
import runpy
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import zipfile
from contextlib import redirect_stdout
from io import StringIO
from importlib import metadata
from pathlib import Path

start = time.monotonic()
root = Path("sentry_rl_ppo")
parser = argparse.ArgumentParser(prog="run_server_pipeline.sh", description="RMUC 2027 native MaskablePPO")
parser.add_argument("--mode", choices=("formal", "smoke"), default="formal")
parser.add_argument("--seeds", help='space-separated training seeds, e.g. "42 43 44"')
for key in ("duration", "total-timesteps", "n-envs", "test-episodes"):
    parser.add_argument("--"+key, type=int)
parser.add_argument("--output-tag")
parser.add_argument("--install-deps", action="store_true")
parser.add_argument("--skip-420s-demo", action="store_true")
a = parser.parse_args()
smoke = a.mode == "smoke"
for key, default in dict(duration=30 if smoke else 420, total_timesteps=48 if smoke else 40320,
                         n_envs=4 if smoke else 0, test_episodes=4 if smoke else 24,
                         seeds="42 43" if smoke else "42 43 44").items():
    if getattr(a,key) is None:
        setattr(a,key,default)
try:
    seeds = list(map(int, a.seeds.split()))
except ValueError:
    parser.error("--seeds requires space-separated integers")
if len(set(seeds)) != len(seeds) or len(seeds) < (2 if smoke else 1):
    parser.error("use distinct training seeds (at least two in smoke mode)")
if not 1 <= a.duration <= 420 or min(a.total_timesteps,a.test_episodes) < 1 or a.n_envs < 0:
    parser.error("invalid duration (1..420), step, episode or environment count")
if any(s < 0 or s >= 2**32 or 2001 <= s <= 2006 or 10001 <= s < 10001+a.test_episodes for s in seeds):
    parser.error("training seeds must be uint32 and separate from validation/test seeds")
tag = a.output_tag if a.output_tag is not None else time.strftime("m5_"+a.mode+"_%Y%m%d_%H%M%S")
if not tag or not tag[0].isalnum() or not all(c.isalnum() or c in "-_." for c in tag):
    parser.error("output tag must be a single name starting with a letter or digit")
out, bundle = root/"runs"/tag, root/"runs"/(tag+"_bundle.tar.gz")
if (tag in ("m3a_180s_seed42","m4_demo_smoke") or out.parent.is_symlink()
        or any(os.path.lexists(path) for path in (out,bundle))):
    parser.error("protected or existing output, choose another --output-tag")
for needed in ("sentry_decision_ws/rl_foundation/src/sentry_rl/decision.py",
               "sentry_decision_ws/src/sentry_arena/backend/mapping.py",
               "examples/claude_opus55_xhigh_2027_team/strategy.py", "config/rules.json"):
    if not Path(needed).is_file():
        sys.exit(f"Missing {needed}. See sentry_rl_ppo/README.md for the Arena prerequisites.")

py = sys.executable
if a.install_deps:
    from importlib.util import find_spec
    if find_spec("pip"):
        install = [py,"-m","pip","install","--no-cache-dir"]
    elif shutil.which("uv"):
        install = ["uv","pip","install","--python",py,"--no-cache"]
    else:
        sys.exit("Install pip or uv in the active environment first")
    if not find_spec("torch"):
        subprocess.run(install+["torch","--index-url","https://download.pytorch.org/whl/cpu"],check=True)
    # Pin a preinstalled CPU/CUDA build so dependency resolution cannot replace it.
    subprocess.run(install+["-r",str(root/"requirements.txt"),"torch=="+metadata.version("torch")],check=True)
if not os.access("simulation/target/release/rmuc-sim",os.X_OK):
    if not shutil.which("cargo"):
        sys.exit("Install stable Rust/Cargo to build rmuc-sim, or use the Docker image")
    subprocess.run(["cargo","build","--locked","--release","--manifest-path","simulation/Cargo.toml",
                    "--bin","rmuc-sim"],check=True)

def command(script,*args):
    return [py,"-u",str(root/script),*map(str,args)]

def smoke_entry(cmd):
    sys.argv = cmd[2:]
    # Print each parallel demo as one block so its rows retain their policy label.
    if Path(sys.argv[0]).name == "demo_sentry.py":
        log = StringIO()
        try:
            with redirect_stdout(log):
                runpy.run_path(sys.argv[0],run_name="__main__")
        finally:
            print(log.getvalue(),end="",flush=True)
        return
    runpy.run_path(sys.argv[0],run_name="__main__")

def run_group(jobs):
    if not smoke:
        for cmd in jobs:
            subprocess.run(cmd,check=True)
        return
    children = []
    try:
        for cmd in jobs:
            p = mp.get_context("fork").Process(target=smoke_entry,args=(cmd,))
            p.start()
            children.append(p)
        for p,cmd in zip(children,jobs):
            p.join()
            if p.exitcode:
                raise subprocess.CalledProcessError(p.exitcode,cmd)
    finally:
        for p in children:
            if p.is_alive():
                os.kill(p.pid,signal.SIGINT)
        for p in children:
            p.join()

cpus = len(os.sched_getaffinity(0))
from sentry_rl_ppo import train_ppo
eff_envs = a.n_envs or train_ppo.auto_envs()
steps, batch = (6, 12) if smoke else train_ppo.formal_rollout(eff_envs, a.duration)
rollout = eff_envs * steps
updates = (a.total_timesteps + rollout - 1) // rollout
interval = 2 if smoke else (max(2, updates // 10) if a.duration >= 420 else 4)
commit = os.environ.get("GIT_COMMIT","unknown")
if Path(".git").exists() and shutil.which("git"):
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
print(f"mode={a.mode} tag={tag} git={commit} cpus={cpus} python={platform.python_version()} "
      f"seeds={seeds} duration={a.duration} budget={a.total_timesteps} n_envs={eff_envs} "
      f"n_steps={steps} batch_size={batch} updates={updates} eval_every_rollouts={interval}")
if smoke:
    gc.freeze()
run_group([command("smoke_m3.py","--unit-only")])
out.mkdir(parents=True)
runs = [out/f"seed_{s}" for s in seeds]
train = [command("train_ppo.py","--seed",seed,"--output-dir",run,"--duration",a.duration,
                 "--total-timesteps",a.total_timesteps,"--n-envs",eff_envs,"--n-steps",steps,
                 "--batch-size",batch,"--eval-every-rollouts",interval,*(["--no-baselines"] if smoke else []))
         for seed,run in zip(seeds,runs)]
# Only smoke overlaps two small 4-environment runs. Formal runs have exclusive CPU use.
width = 2 if smoke else 1
for i in range(0,len(train),width):
    print("training",seeds[i:i+width],"baselines",not smoke)
    run_group(train[i:i+width])

# best.zip follows eval_shaped. Look up eval_v1 at the saved step, never at an unrelated peak.
candidates = []
for seed,run in zip(seeds,runs):
    header,*history = json.loads((run/"training_log.json").read_text())
    assert header["config"]["n_envs"] == eff_envs and len(history) == updates
    with zipfile.ZipFile(run/"best.zip") as z:
        saved = json.loads(z.read("data"))
    assert saved["seed"] == seed
    step = saved["num_timesteps"]
    row = next(r for r in history if r["steps"] == step)
    if "eval_v1" in row:
        score = row["eval_v1"]
    elif row.get("best_source") == "final_before_first_validation":
        # Very short custom budgets can finish before the first scheduled evaluation.
        from sentry_rl_ppo.train_ppo import VALIDATION, evaluate_parallel, scores
        score = scores(evaluate_parallel(run/"best.zip",a.duration,VALIDATION,n_envs=eff_envs))["eval_v1"]
    else:
        raise RuntimeError(f"Missing validation for {run} step {step}")
    model = str((run/"best.zip").relative_to(out))
    candidates.append(dict(seed=seed,model=model,steps=step,eval_v1=score))
    print(f"checkpoint {model} step={step} eval_v1={score:.6f}")
best = max(candidates,key=lambda c:c["eval_v1"])
print(f"selected {best['model']} elapsed_s={time.monotonic()-start:.2f}")

def demo(duration,name,*policy):
    return command("demo_sentry.py",*policy,"--seed",10001,"--duration",duration,
                   "--output-dir",out/"demos"/name)

workers = min(cpus,12 if smoke else eff_envs)
eval_dir = out/f"evaluation_{a.duration}s"
evaluation = command("evaluate_all.py","--run-dirs",*runs,"--duration",a.duration,"--first-test-seed",10001,
                     "--test-episodes",a.test_episodes,"--n-workers",workers,
                     "--output-dir",eval_dir)
best_run = (out/best["model"]).parent
model_args = ["--model",out/best["model"]]
policies = {"untrained_step0":["--model",best_run/"untrained_step0.zip"],
            "masked_random":["--policy","masked_random"], "heuristic":["--policy","heuristic"],
            "trained":model_args}
demos = {f"{name}_{a.duration}s":args for name,args in policies.items()}
run_group([evaluation,*(demo(a.duration,name,*args) for name,args in demos.items())])
subprocess.run(command("plot_visual_comparison.py","--dirs",*(out/"demos"/name for name in demos),
                       "--output",eval_dir/"visual_before_after.png"),check=True)
if not smoke and a.duration != 420 and not a.skip_420s_demo:
    subprocess.run(demo(420,"trained_420s_full_match",*model_args),check=True)

files = {str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()
         for p in sorted(out.rglob("*")) if p.is_file()}
manifest = dict(mode=a.mode,tag=tag,git_commit=commit,cpu_count=os.cpu_count(),available_cpus=cpus,
                python=platform.python_version(),torch=metadata.version("torch"),
                stable_baselines3=metadata.version("stable-baselines3"),seeds=seeds,duration=a.duration,
                total_timesteps=a.total_timesteps,n_envs=eff_envs,n_steps=steps,batch_size=batch,updates=updates,
                eval_every_rollouts=interval,test_seeds=list(range(10001,10001+a.test_episodes)),
                candidates=candidates,best_model=best["model"],best_eval_v1=best["eval_v1"],
                elapsed_s=round(time.monotonic()-start,3),files=files)
(out/"SERVER_RUN_MANIFEST.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
with tarfile.open(bundle,"x:gz") as archive:
    archive.add(out,arcname=tag)
print(f"完成 {len(files)} 个结果文件，耗时 {time.monotonic()-start:.2f}s。下载 {bundle} "
      f"({bundle.stat().st_size/2**20:.3f} MiB)，解压后打开 demos 下的 demo_replay.html")
PY
