# RMUC 2027 哨兵 PPO · 服务器部署

PPO（近端策略优化）让哨兵在仿真对局中试错，根据累计奖励改进决策，并限制每次策略更新的幅度。这里使用 MaskablePPO，每 5 秒读取 51 维状态，从 12 个动作中过滤掉不可用项，再决定进攻、防守或补给。

以下命令在 **24 核 Ubuntu 工作站**上运行 Arena 仿真，不连接实车。用普通用户打开 Bash，确认已安装 Git 和 Docker，在同一终端依次执行。遇到报错先看文末排障。

## 1. 从 GitHub 下载并构建

```bash
docker info
git clone --depth 1 --branch sentry-rl-server \
  https://github.com/mayuanlong183246/sentry_tactic_RL.git ~/sentry_job
cd ~/sentry_job
JOB=sentry-$(date +%Y%m%d-%H%M%S)
mkdir -p runs
echo "$JOB" > runs/job
DOCKER_BUILDKIT=1 docker build -f sentry_rl_ppo/Dockerfile \
  --build-arg GIT_COMMIT="$(git rev-parse HEAD)" -t "$JOB" .
```

`JOB` 是本次任务名。Docker 在镜像内编译仿真引擎并安装 CPU 版 PyTorch，宿主机无需安装 Python、Rust 或 CUDA。

## 2. 先跑一次短测试

```bash
RUN=(--init --network none --cpuset-cpus=0-21 --shm-size=2g
     --tmpfs /tmp:rw,nosuid,size=4g --pids-limit=4096 --ulimit nofile=65536:65536
     --user "$(id -u):$(id -g)" --mount "type=bind,src=$PWD/runs,dst=/app/sentry_rl_ppo/runs")
docker run --rm "${RUN[@]}" "$JOB" --mode smoke --output-tag "${JOB}_check"
```

`RUN` 让容器离线运行，给桌面留两个核，用内存存放临时文件，并以当前用户身份保存结果。短测试会跑通训练、评估和回放。确认生成 `runs/${JOB}_check_bundle.tar.gz` 后再继续。

## 3. 后台正式训练

```bash
docker run -d --name "$JOB" "${RUN[@]}" "$JOB" --mode formal --output-tag "$JOB" \
  --n-envs 16 --duration 420 --total-timesteps 53760 --seeds "42 43 44" --test-episodes 24
nohup systemd-inhibit --what=sleep:idle --why="$JOB" docker wait "$JOB" \
  > "runs/$JOB.exit" 2>&1 </dev/null &
sleep 2
systemd-inhibit --list
```

- `--n-envs 16 --duration 420` 并行跑 16 个环境，每局最长 7 分钟，共 84 次决策。
- `--total-timesteps 53760` 每个种子训练 53,760 步，正好 40 轮 PPO 更新。
- `--seeds "42 43 44" --test-episodes 24` 依次训练三份模型，再用相同的 24 个独立场景对比策略。
- `-d` 让训练在后台运行。断开 ToDesk 前确认休眠锁列表里有任务名，并保持桌面用户登录。

## 4. 看进度、取结果

```bash
cd ~/sentry_job
JOB=$(cat runs/job)
docker stats --no-stream "$JOB"
docker logs -f --tail 20 "$JOB"
```

`stats` 查看资源占用，`logs` 跟踪进度。按 Ctrl+C 只退出日志查看。训练完成后，`cat "runs/$JOB.exit"` 应显示 `0`。提前终止用 `docker stop -t 15 "$JOB"`，当前不支持断点续训。

**拷走 `runs/${JOB}_bundle.tar.gz`**。解压后打开 `demos/trained_420s/demo_replay.html` 看回放，查看 `evaluation_420s/evaluation_summary.csv` 对比得分和存活率。选中的模型路径在 `SERVER_RUN_MANIFEST.json` 的 `best_model` 中。

确认结果包可解压后，执行 `docker rm "$JOB" && docker image rm --no-prune "$JOB"` 清理本次容器和镜像。只在确认目录为本次独用后删除 `~/sentry_job`。

## 常见问题

| 现象 | 解决办法 |
|---|---|
| Docker 权限不足或结果目录报 `PermissionError` | 用普通用户创建 `runs`。需要提权时只给 Docker 命令加 `sudo`，构建用 `sudo env DOCKER_BUILDKIT=1 docker build …`，保留 `--user`。 |
| 构建找不到 `simulation/` | 确认分支为 `sentry-rl-server`，在仓库根目录执行构建，保留命令末尾的 `.`。 |
| 拉取基础镜像时 TLS 超时 | 先检查 Docker Hub 连接。若有可用的镜像缓存，在构建时用 `--build-arg RUST_IMAGE=镜像地址` 和 `--build-arg PYTHON_IMAGE=镜像地址` 指定完整镜像名。 |
| 下载依赖超时 | 在构建命令的 `-t` 前按需加 `--build-arg APT_MIRROR=https://mirrors.tuna.tsinghua.edu.cn`、`--build-arg CRATES_MIRROR=https://rsproxy.cn/index/` 或 `--build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple`。 |
| CPU 编号无效或策略超时 | 其他机器先删去 `--cpuset-cpus=0-21`。负载过高时改用 `--n-envs 12`。 |
| 任务名或输出已存在 | 用新任务名从第 1 步的 `JOB=` 行重新执行，保留已有结果。 |
| ToDesk 断开后训练停滞 | 查看 `systemd-inhibit --list` 和 `runs/$JOB.exit`。若训练仍在运行，只重启防休眠命令，避免重复开训。 |
