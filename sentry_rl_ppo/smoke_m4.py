"""M4 bounded acceptance. Reference rollout uses a separate, uninstrumented wrapper."""
from time import perf_counter
START = perf_counter()
import base64
import gzip
from hashlib import sha256
import json
import math
import multiprocessing as mp
from pathlib import Path
import re
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
M3A = ROOT/"runs/m3a_180s_seed42"
OUT = ROOT/"runs/m4_demo_smoke"
HEADINGS = ("1. 环境授权观测 (Authorized Observation)", "2. 软件规则约束 (Action Mask & Reasons)",
            "3. 模型输出概率分布 π(a|s)", "4. 动作执行反馈 (Execution Feedback)",
            "5. 双轨奖励结算 (Official V1.0 & Shaped Reward)")


def protected():
    paths = [ROOT/(k+".py") for k in ("env_wrapper","armed_backend","heuristic_policy","train_ppo",
             "evaluate_all","verify_algorithm","smoke_m1","smoke_m2","smoke_m3")]
    paths += [ROOT.parent/"simulation/target/release/rmuc-sim", ROOT.parent/"rmuc_arena/sdk.py"]
    paths += sorted(p for p in M3A.rglob("*") if p.is_file())
    return {str(p.relative_to(ROOT.parent)):sha256(p.read_bytes()).hexdigest() for p in paths}


def timeout(*_):
    raise TimeoutError("M4 smoke exceeded local time budget")


if __name__ == "__main__":
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, 145-(perf_counter()-START))
    before = protected()

import numpy as np
from sentry_rl.point_geometry import in_zone
from sentry_rl_ppo import demo_sentry as demo
from sentry_rl_ppo.train_ppo import MaskablePPO, Logger, make_model, parse_args
from sentry_rl_ppo.verify_algorithm import CalibratedTacticalEnv, DummyVecEnv, G


def geometry():
    for team,other in (("red","blue"),("blue","red")):
        with demo.FastDecisionSession(demo.RunConfig(team=team)) as session:
            pts = demo.anchors(session)
        assert len(pts) == 11 and "M04" not in pts
        for key,zone in dict(A01=other+"_outpost", D01=team+"_outpost", R02=team+"_outpost",
                             R01=team+"_supply").items():
            assert in_zone(pts[key], G.zones[zone]), (team,key,pts[key],zone)
        print(f"geometry PASS team={team} anchors=11 A01 D01 R02 R01 inside=True")
    for bad in (M3A, ROOT.parent):
        try:
            demo.output_path(bad)
        except ValueError:
            continue
        raise AssertionError(f"An unsafe output path was accepted: {bad}")


def train_temp(tmp):
    path = tmp/"temp_51.zip"
    a = parse_args(["--n-envs","8","--n-steps","48","--total-timesteps","3072","--seed","42"])
    vec = DummyVecEnv([lambda: CalibratedTacticalEnv(training=True)]*a.n_envs)
    try:
        model = make_model(a, vec)
        model.set_logger(Logger(str(tmp), []))
        original = model.policy.action_net.weight.detach().clone()
        model.learn(total_timesteps=a.total_timesteps, log_interval=None)
        delta = (model.policy.action_net.weight.detach()-original).norm().item()
        assert delta > 0 and model.num_timesteps == 3072 and model.observation_space.shape == (51,)
        model.save(path)
        print(f"proxy PASS training=True steps=3072 features=51 actor_delta_L2={delta:.8f} temp_51.zip")
    finally:
        vec.close()
    return path


def artifacts(out, team, seed, count, legacy=False):
    js, html, png = [out/name for name in demo.FILES]
    trace = json.loads(js.read_text(encoding="utf8"))
    json.dumps(trace, allow_nan=False)
    steps, meta = trace["steps"], trace["meta"]
    assert (meta["team"],meta["seed"],meta["input_dim"]) == (team,seed,45 if legacy else 51)
    assert (meta["checkpoint"] == demo.LEGACY) == legacy
    assert tuple(trace["feature_names"]) == demo.FEATURE_NAMES and tuple(trace["actions"]) == demo.ORDER
    assert len(steps) == trace["summary"]["steps"] == count and len(trace["action_points"]) == 11
    page = html.read_text(encoding="utf8")
    assert html.stat().st_size > 20*1024 and not re.search(r"https?://",page,re.I)
    assert all(title in page for title in HEADINGS) and (demo.LEGACY in page) == legacy
    payload = re.search(r'<script id="replay-data"[^>]*>([^<]+)</script>',page).group(1)
    replay = json.loads(gzip.decompress(base64.b64decode(payload, validate=True)))
    assert replay["trace"] == trace and all(replay["field"][k] for k in ("terrain","zones","obstacles"))
    frames = replay["frames"]
    assert len(frames) == trace["summary"]["frames"] and frames[-1]["tick"] == count*demo.PERIOD
    assert all(0 < b["tick"]-a["tick"] <= 2 for a,b in zip(frames,frames[1:]))
    starts = [next(f["tick"] for f in frames if f["step_index"] == i) for i in range(count)]
    assert starts == [d["tick"] for d in steps]
    assert trace["summary"]["no_command"] == sum(d["command"] == "NO_COMMAND" for d in steps)
    shots = [0]*count
    for frame in frames:
        assert len(frame["robots"]) == 10 and all("yaw" in r for r in frame["robots"])
        for e in frame["shots"]:
            # A boundary frame can contain shots from the window that just ended.
            assert abs(frame["tick"]-e["tick"]-1) <= 1
            if e["tick"] >= steps[0]["tick"]:
                j = (e["tick"]-steps[0]["tick"]) // demo.PERIOD
                assert steps[j]["tick"] <= e["tick"] < steps[j]["end_tick"]
                shots[j] += int(e["robot"] == team+"-7")
    assert shots == [d["shots"] for d in steps] and sum(shots) == trace["summary"]["shots"]
    for d in steps:
        p,mask = np.array(d["probs"]),np.array(d["wrapper_mask"])
        assert len(d["obs"]) == 51 and p.shape == mask.shape == (12,) and mask[d["action_index"]]
        assert np.all(p>=0) and (p[~mask]==0.).all() and abs(p.sum()-1.) <= 1e-12
        assert abs(d["entropy"]+sum(v*math.log(v) for v in p if v)) <= 1e-12
        assert len(d["shaped_terms"]) == 7 and set(d["reasons"]) == set(demo.ORDER)
        assert abs(sum(d["shaped_terms"].values())-d["shaped_reward"]) <= 1e-12
        if meta["policy"] == "heuristic":
            assert np.count_nonzero(p)==1 and p[d["action_index"]]==1.
    assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") and png.stat().st_size > 30*1024
    print(f"artifacts PASS team={team} seed={seed} steps={count} obs=51 masked_p=0 "
          f"frames={len(frames)} shots={sum(shots)} exact_seek=True panels=5 offline=True png=True")
    return trace


def reference(path):
    model = MaskablePPO.load(path, device="cpu")
    assert model.num_timesteps == 3072 and model.observation_space.shape == (51,)
    rows = []
    with demo.SentryTrainingWrapper(duration=60) as env:
        obs, info = env.reset(seed=10001)
        for i in range(12):
            mask, raw = env.action_masks(),env.env.action_masks()
            act,_ = model.predict(obs, deterministic=True, action_masks=mask)
            before_obs, tick = obs.copy(), info["tick"]
            obs, shaped, done, trunc, info = env.step(int(act))
            assert not trunc and done == (i == 11)
            command = info["selected"] if info["result"] != "NO_COMMAND" else None
            rows.append(dict(obs=before_obs, tick=tick, end_tick=info["tick"], raw_mask=raw, wrapper_mask=mask,
                             action_index=int(act), selected=info["selected"] or "NO_COMMAND",
                             command=command or "NO_COMMAND",
                             result=info["result"], shots=info["shots"], reward_v1=info["reward_v1"],
                             shaped_reward=shaped, cumulative_v1=env.v1, cumulative_shaped=env.shaped))
    assert env.battle.reaped
    return rows, info["episode_reward_v1"], info["episode_shaped_reward"]


def equivalence(path):
    cmd = [sys.executable,"-u",str(ROOT/"demo_sentry.py"),"--model",str(path),"--seed","10001",
           "--duration","60","--output-dir",str(OUT)]
    with subprocess.Popen(cmd) as child:
        try:
            rows,v1,shaped = reference(path)
            if child.wait():
                raise subprocess.CalledProcessError(child.returncode, cmd)
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                child.wait(timeout=4)
    trace = artifacts(OUT,"red",10001,12)
    assert trace["meta"]["sha256"] == sha256(path.read_bytes()).hexdigest()
    print("compare step tick selected command    obs_max_abs raw_mask wrapper_mask action delta_V1 delta_shaped")
    for i,(ref,d) in enumerate(zip(rows,trace["steps"],strict=True),1):
        for k in ("obs","raw_mask","wrapper_mask"):
            np.testing.assert_array_equal(ref[k],d[k],err_msg=f"step {i}: {k}")
        for k in ("tick","end_tick","action_index","selected","command","result","shots"):
            assert ref[k] == d[k],(i,k,ref[k],d[k])
        for k in ("reward_v1","shaped_reward","cumulative_v1","cumulative_shaped"):
            assert abs(d[k]-ref[k]) <= 1e-12,(i,k,ref[k],d[k])
        print(f"compare {i:4} {d['tick']:4} {d['selected']:>8} {d['command']:<10} {np.max(abs(ref['obs']-d['obs'])):g} "
              f"equal equal equal {d['reward_v1']-ref['reward_v1']:g} {d['shaped_reward']-ref['shaped_reward']:g}")
    dv,ds = trace["summary"]["reward_v1"]-v1,trace["summary"]["shaped_reward"]-shaped
    assert max(abs(dv),abs(ds)) <= 1e-12
    print(f"equivalence PASS 12/12 V1={v1:.12g} shaped={shaped:.12g} delta_V1={dv:g} delta_shaped={ds:g} reaped=True")


def main():
    print(f"protected SHA-256 before={len(before)} archive={sum('m3a_180s_seed42/' in p for p in before)}")
    geometry()
    with TemporaryDirectory(dir=ROOT/".cache") as directory:
        tmp = Path(directory)
        equivalence(train_temp(tmp))
        legacy = ["--model",str(M3A/"best.zip"),"--duration","15","--seed","10002",
                  "--output-dir",str(tmp/"legacy")]
        try:
            demo.main(legacy)
        except ValueError as e:
            assert demo.LEGACY in str(e) and "--allow-legacy-45" in str(e)
            print("legacy rejection PASS",e)
        else:
            raise AssertionError("legacy checkpoint accepted without opt-in")
        demo.main(legacy+["--allow-legacy-45"])
        artifacts(tmp/"legacy","red",10002,3,legacy=True)
        demo.main(["--team","blue","--policy","heuristic","--duration","15","--seed","10003",
                   "--output-dir",str(tmp/"blue")])
        artifacts(tmp/"blue","blue",10003,3)
    assert not tmp.exists()
    subprocess.run([sys.executable,"-u",str(ROOT/"smoke_m3.py"),"--unit-only"],check=True)
    after = protected()
    assert before == after, sorted(p for p in before.keys()|after.keys() if before.get(p) != after.get(p))
    for path,digest in before.items():
        print("SHA-256 unchanged",digest,path)
    assert not mp.active_children() and not any(p.read_text().strip() for p in Path("/proc/self/task").glob("*/children"))
    elapsed = perf_counter()-START
    assert elapsed < 150
    print(f"M4 PASS protected={len(before)}/{len(before)} unchanged=True legacy=True blue=True "
          f"temp_clean=True elapsed_s={elapsed:.3f} children=0")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O for acceptance assertions")
    main()
    signal.setitimer(signal.ITIMER_REAL, 0)
