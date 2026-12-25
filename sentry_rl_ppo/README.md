# RMUC 2027 哨兵 PPO 训练与回放

在 Arena 仓库根目录执行下列命令。正式训练放在 Linux 服务器上，本地只做冒烟。使用原版 `rmuc-sim`，每次高层决策覆盖 5 秒。当前模型输入为 51 维，输出为 12 个带掩码的离散动作。

| 入口 | 用途 |
|---|---|
| `armed_backend.py`、`config/action_points_armed_v1.json` | 原版仿真会话、导航与动作点 |
| `env_wrapper.py`、`heuristic_policy.py` | 授权观测、动作掩码、双轨奖励与规则基线 |
| `train_ppo.py`、`evaluate_all.py` | MaskablePPO 训练、独立测试、反事实探针与出图 |
| `demo_sentry.py` | 独立加载模型并导出离线 HTML、PNG 与 JSON |
| `plot_visual_comparison.py` | 从四套同种子回放生成 180 DPI 轨迹对比图 |
| `smoke_m1.py` 至 `smoke_m5.py`、`verify_algorithm.py`、`inspect_policy.py` | 分阶段验收、算法验证与历史实验诊断 |
| `run_server_pipeline.sh`、`requirements.txt`、`Dockerfile`、`Dockerfile.dockerignore` | 服务器入口、依赖和多阶段构建 |

## 1. nuc2 的正式参数

借用的 Ubuntu 工作站只使用已有的 Docker。请在普通用户的 Bash 中操作，保留 GNOME、ToDesk 和 Conda 现状。宿主机不运行 apt、conda、pip、rustup 安装，也不需要 NVIDIA 容器工具。首选下文路线 A，目标机只接收镜像压缩包。在目标机上不要运行裸机脚本或加 `--install-deps`。

| 项目 | Core Ultra 7 270K Plus，24 物理核、无 SMT、64 GB RAM | 选择依据 |
|---|---|---|
| 并行度 | `--n-envs 16 --duration 420` | `auto_envs()` 对 24 个可用 CPU 折半得到 12。显式 16 增加采样并行度。每个环境还会启动引擎和策略进程，实际 CPU 占用随负载变化。下面另用 CPU 集合给 gnome-shell 和 ToDesk 留出两个不运行本容器的核心。 |
| 每次更新 | 84 步 × 16 = 1,344 步，`n_steps=84`，`batch_size=112` | 满时对局恰好覆盖 0–420 秒，每轮同时包含前中后期。每个 epoch 有 12 个完整小批，10 个 epoch 共 120 次梯度更新。 |
| 推荐预算 | `--total-timesteps 53760 --seeds "42 43 44" --test-episodes 24` | 每种子 640 场满时等效、40 轮，比标准档多 1/3 更新，用深度档 2/3 的训练步数。三种子依次运行，验证每 4 轮一次。 |
| 计算与模型 | CPU 版 PyTorch，Actor 51 → 128 → 128 → 12，独立 Critic，学习率 3e-4 → 1e-4，γ 0.98，GAE λ 0.95，熵系数 0.015 | 小批量前向配合原生多进程采样，避免占用两张 RTX 5060 Ti 和引入 CUDA 依赖。没有做 CPU/GPU 对照测速。 |

`run_server_pipeline.sh` 的 `formal` 默认仍为 40,320 步、自动并行、420 秒。推荐档需显式传参。`train_ppo.py` 的单独 CLI 使用自己的默认值。本地 `smoke_m5.py` 核验 16 个 worker 的参数与种子序列。每个训练种子内，按 `seed + 1000 × rank` 起步并跳过 2001..2006 和 10001..10500。种子 42 下 worker 10 从 10042 跳到 10501..10560，worker 11 从 11042 开始。不同训练种子的环境序列可以部分重合，均与验证、盲测隔离。

## 2. 三档规模、排期与效果判断

### 规模按满时对局折算

每局 420 秒 × 20 Hz = 8,400 个物理 tick，每个 5 秒决策最多 100 tick。下表中轮数和间隔按单个种子计，梯度次数列给出单种子和三种子合计。其余数字合计三个种子，不含独立的 smoke。

| 每种子步数 | 轮数 / 验证间隔 | 梯度更新 单 / 总 | 训练步数 / 等效场次 | 全流程场次 | 全流程 tick | 累计仿真小时 | 结果包估算 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 标准 40,320 | 30 / 3 | 3,600 / 10,800 | 120,960 / 1,440 | 1,870 | 15,708,000 | 218.17 | 12–25 MiB |
| **推荐 53,760** | **40 / 4** | **4,800 / 14,400** | **161,280 / 1,920** | **2,350** | **19,740,000** | **274.17** | **12–25 MiB** |
| 深度 80,640 | 60 / 6 | 7,200 / 21,600 | 241,920 / 2,880 | 3,310 | 27,804,000 | 386.17 | 12–25 MiB |

- 固定开销为 430 场。训练前 3 种子 × 3 基线 × 6 局 = 54 场，周期验证 3 × 10 × 6 = 180 场。`evaluate_all.py` 在 10001..10024 上共跑 24 ×（随机 1 + 规则 1 + 初始 3 + 已训 3）= 192 场，另录 10001 同种子回放 4 场。
- 所有预算整除 1,344。若提前结束，SB3 会 reset 补足步数，训练实际局数可能更多、验证及回放实际 tick 可能更少。精确局数查 `training_log.json` 的 `episodes` 和逐局 CSV。底层交互量不等于落盘量。
- 包大小按本地 2 种子 30 秒 smoke 约 7.3 MiB、3 组各 5 个模型、4 份最长 4,201 帧的 10 Hz HTML 及图表估计。只存模型、日志、统计和指定演示，不逐场存训练回放，三档体积接近。镜像包另计，传输前用 `du -h` 实测。

### 墙钟估算（小时）

`runs/m3a_180s_seed42/training_log.json` 记录本机 8 环境、180 秒、12,288 步，末轮累计采样 1.8899 步/秒，含验证共 7,577 秒。仅作量级参考。下表是假设 nuc2 空闲时的排期模型，未在该机测速。训练与盲测按 16 并行合计 3–5 步/秒，基线及验证每次只有 6 局，按 1.5–2.5 步/秒。四套回放串行，按 0.25–0.45 步/秒加上绘图打包估算。端到端另留 10% 给更新、重置及调度波动，不含构建、传输、预检和人为暂停。

| 预算 | 采样 | 基线 | 周期验证 | 盲测 | 回放打包 | 端到端含余量 |
|---|---:|---:|---:|---:|---:|---:|
| 40,320 | 6.72–11.20 | 0.50–0.84 | 1.68–2.80 | 0.90–1.49 | 0.25–0.45 | 11.1–18.5 |
| **53,760** | **8.96–14.93** | 0.50–0.84 | 1.68–2.80 | 0.90–1.49 | 0.25–0.45 | **13.5–22.6** |
| 80,640 | 13.44–22.40 | 0.50–0.84 | 1.68–2.80 | 0.90–1.49 | 0.25–0.45 | 18.4–30.8 |

推荐档可先借满一天。首个种子到第 4 轮时，按 `(161280 - 已采步数) / fps / 3600` 修正剩余采样小时。`fps` 只计采样，需另加剩余验证、测试、回放。用三条 step 0 的累计 `elapsed_s` 差值估算一批 6 局的耗时。过热、后台负载或 RPC 超时均可能超出表中范围。

### 如何判断训练有用

- 历史依据有限。M3-A 旧 45 维在 6 个 **180 秒验证种子** 上，末次官方回报 49.13，初始 0.31、随机 21.98、规则 27.04，末轮 EV 0.315、末五轮 EV 均值 0.412、末轮熵 1.557 nat。当前 51 维的 M3.6 测试覆盖弱态、控制权与补给。保留的 `runs/m36_terminal.log` 是较早的 6/10 记录，其中代理环境末五轮 EV 0.850，未见后续 10/10 原始日志。代理结果和旧版验证分均不能外推成 420 秒盲测成绩。
- 建议观察最后 5 轮平均 `explained_variance` 约 0.35–0.80、`entropy` 约 0.8–1.9 nat，并联看验证曲线和动作频次。范围用于诊断，不设成通过线。EV 长期接近 0 或负数、熵过早接近 0 且回报下滑时要排查。掩码可选动作数 k 变化会改变熵上限 ln(k)，单一可选动作时为 0。
- 希望 best 的 24 局官方回报均值超过 Untrained Step 0 与 Masked Random，先检验 3 个训练种子中至少 2 个的配对均差同时为正。追平 Heuristic 是进阶目标。分别检查逐种子差值、跨种子标准差、存活率、发数和补给频次。若只有塑形回报提升或波动覆盖差距，应保留未证实结论。
- 看 `demo_replay.html` 的时间轴和 `visual_before_after.png` 四宫格，对照前 180 秒与后 240 秒是否随前哨控制、队友覆盖切换攻防，低血或虚弱时是否回满控前哨或泉水，缺弹是否回补，驻点能否持续开火且减少无效改派。临时控制不能解除虚弱，低弹还会受到远程购弹影响。底层策略负责瞄准开火，5 秒高层决策、有限视野、固定对手和单局演示均限制归因。能采到后半场不保证每种后期事件都触发或已学会。

## 3. 纯容器交付

### 目标机共用准备

先在 nuc2 开一个普通用户 Bash 终端，保留该终端的变量。需要已授权的本地 Linux Docker daemon、BuildKit 和 systemd。若 Docker 不可用，请联系机主，不在借用机上安装软件或更改用户组。确认 `docker info` 指向本机，使用常规 rootful daemon，无 userns 重映射。输出目录由本人创建。下面的 `SUDO` 数组在有 Docker 权限时为空，仅在需要时给 Docker 子命令加 sudo。

```bash
set -euo pipefail
HOST_UID=$(id -u)
HOST_GID=$(id -g)
test "$HOST_UID" -ne 0
SUDO=()
if ! docker info >/dev/null 2>&1; then sudo -v; SUDO=(sudo -n); fi
"${SUDO[@]}" docker info
lscpu -e=CPU,CORE,ONLINE
JOB="$HOME/sentry_job"
mkdir -m 700 "$JOB"    # 已存在会停止，不能复用他人的工作目录
mkdir -p "$JOB/runs"
ID=m53-$(cat /proc/sys/kernel/random/uuid)
printf '%s\n' "$ID" > "$JOB/.m53-job"
IMAGE="sentry-rl-ppo:$ID"
if "${SUDO[@]}" docker image inspect "$IMAGE" >/dev/null 2>&1; then exit 1; fi
echo "$ID"
```

### 路线 A · 推荐，离线搬运

**本地 x86_64 Linux 的 Arena 完整仓库根目录**执行。输入上一步显示的 ID。确认包含本地改动的配套源码，`GIT_COMMIT` 仅标识基准提交，未提交内容以镜像为准。保留构建摘要和镜像包的 SHA-256。

```bash
set -euo pipefail
read -rp '粘贴 nuc2 的 m53-... ID ' ID
[[ $ID =~ ^m53-[0-9a-f-]{36}$ ]]
IMAGE="sentry-rl-ppo:$ID"
DOCKER_BUILDKIT=1 docker build -f sentry_rl_ppo/Dockerfile \
  --build-arg GIT_COMMIT="$(git rev-parse HEAD)" -t "$IMAGE" .
docker save "$IMAGE" | gzip -1 > "$HOME/$ID.tar.gz"
sha256sum "$HOME/$ID.tar.gz"
# 可直接用 ToDesk 传这个单文件到目标机 ~/sentry_job/。已配置 SSH 时也可执行
# scp "$HOME/$ID.tar.gz" nuc2:sentry_job/
```

**回到 nuc2**，复制本地校验值。只加载刚才自己导出的单标签镜像。全程无需在目标机克隆、下载依赖或构建。

```bash
read -rp '本地镜像包 SHA-256 ' EXPECTED
printf '%s  %s\n' "$EXPECTED" "$JOB/$ID.tar.gz" | sha256sum -c -
if ((${#SUDO[@]})); then sudo -v; fi
if "${SUDO[@]}" docker image inspect "$IMAGE" >/dev/null 2>&1; then exit 1; fi
"${SUDO[@]}" docker load -i "$JOB/$ID.tar.gz"
```

### 路线 B · 仅在目标机临时目录构建

与 A 二选一。仅使用已经具备配套源码的部署分支。下列检查失败时回到 A。对这次 `git clone` 单独禁用凭据保存，不改全局配置。BuildKit 使用 `sentry_rl_ppo/Dockerfile.dockerignore` 白名单，从仓库根目录传入 `.`。不传镜像参数时使用官方源。

```bash
read -rp '部署仓库 URL ' REPO
read -rp '部署分支 ' BRANCH
git -c credential.helper= clone --depth 1 --single-branch --branch "$BRANCH" "$REPO" "$JOB/src"
cd "$JOB/src"
test -f simulation/nav_lab.rs
test -f sentry_decision_ws/rl_foundation/src/sentry_rl/decision.py
test -f sentry_decision_ws/src/sentry_arena/backend/mapping.py
test -f sentry_rl_ppo/Dockerfile.dockerignore
if ((${#SUDO[@]})); then sudo -v; fi
"${SUDO[@]}" env DOCKER_BUILDKIT=1 docker build -f sentry_rl_ppo/Dockerfile \
  --build-arg GIT_COMMIT="$(git rev-parse HEAD)" -t "$IMAGE" .
```

校园网可用下列命令**替代**上面的 build。`APT_MIRROR` 为含协议的 Debian 站点根 URL，`CRATES_MIRROR` 填索引 URL，不加 `sparse+`。若 Docker Hub 不通，`REGISTRY` 可指向校方可信 Docker Hub 缓存（含路径前缀，不含协议及尾斜线），保留 `library/` 路径。若有兼容的 CPU wheel 源，可设置 `CPU_WHL`。仅替换普通 PyPI 源不会改变 torch 下载源。不要传私有凭据或禁用 TLS。

```bash
cd "$JOB/src"
if ((${#SUDO[@]})); then sudo -v; fi
"${SUDO[@]}" env DOCKER_BUILDKIT=1 docker build -f sentry_rl_ppo/Dockerfile \
  --build-arg GIT_COMMIT="$(git rev-parse HEAD)" \
  --build-arg RUST_IMAGE="${REGISTRY:-docker.io}/library/rust:1-bookworm" \
  --build-arg PYTHON_IMAGE="${REGISTRY:-docker.io}/library/python:3.12-slim-bookworm" \
  --build-arg APT_MIRROR=https://mirrors.tuna.tsinghua.edu.cn \
  --build-arg CRATES_MIRROR=https://rsproxy.cn/index/ \
  --build-arg PYTORCH_CPU_INDEX_URL="${CPU_WHL:-https://download.pytorch.org/whl/cpu}" \
  --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
  -t "$IMAGE" .
```

### 两条路线共用的容器预检和正式训练

确认机器的 CPU 编号为 0..23 且 0..21 可用后再照抄。下面限制本容器只能使用 0..21，给桌面留出 22、23。其他机器应相应调整 CPU 列表。全程只绑定结果目录。训练进程以调用者的 UID/GID 运行，容器无外网，临时文件和缓存位于内存盘。不要将宿主机 Docker socket 挂进训练容器。

```bash
cd "$JOB"
if ((${#SUDO[@]})); then sudo -v; fi
"${SUDO[@]}" docker image inspect -f '{{.Id}}' "$IMAGE" > "$JOB/image.id"
RUN=(--init --network none --pull=never --cpuset-cpus=0-21 --shm-size=2g
     --tmpfs /tmp:rw,nosuid,size=4g --pids-limit=4096 --ulimit nofile=65536:65536
     --user "${HOST_UID}:${HOST_GID}" --label "sentry.job=$ID"
     --mount "type=bind,src=$JOB/runs,dst=/app/sentry_rl_ppo/runs")
time "${SUDO[@]}" docker run --rm --name "$ID-check" "${RUN[@]}" "$IMAGE" \
  --mode smoke --output-tag preflight
test -s "$JOB/runs/preflight_bundle.tar.gz"
foreign=$(find "$JOB/runs" \( ! -uid "$HOST_UID" -o ! -gid "$HOST_GID" \) -print -quit)
test -z "$foreign"
```

预检预留约 2 分钟，实际取决于机器负载。两种子各 48 步、4 环境、30 秒，跳过训练前基线，仍执行验证、24 场独立评估、四套回放和打包。只有完整退出且属主检查通过才启动正式任务。两次运行使用不同标签，不覆盖旧输出。

```bash
if ((${#SUDO[@]})); then sudo -v; fi
CID=$("${SUDO[@]}" docker run -d --name "$ID" "${RUN[@]}" "$IMAGE" \
  --mode formal --output-tag formal_01 --n-envs 16 --duration 420 \
  --total-timesteps 53760 --seeds "42 43 44" --test-episodes 24)
printf '%s\n' "$CID" > "$JOB/container.id"
nohup systemd-inhibit --what=sleep:idle --mode=block --why="$ID" \
  "${SUDO[@]}" docker wait "$CID" > "$JOB/wait.log" 2>&1 </dev/null &
sleep 2
systemd-inhibit --list | grep -F "$ID" || cat "$JOB/wait.log"
```

断开 ToDesk 前必须确认锁已出现。保持图形用户会话登录，避免重启或注销。`docker wait` 在容器结束时将退出码写到 `wait.log`，锁随命令结束释放。锁申请失败时可重新授权并单独重启该守护命令，不要重复启动训练。短局实验可在一次独立运行中改用 `--duration 180 --total-timesteps 30720`，需另取输出名。

### 监控、暂停与精确清理

在新的普通用户 Bash 终端可用下面的命令恢复标识。`logs -f` 与 `stats` 可分别开终端观察，Ctrl+C 只退出查看。需要 sudo 时按需重新 `sudo -v`。

```bash
JOB="$HOME/sentry_job"
ID=$(cat "$JOB/.m53-job")
IMAGE="sentry-rl-ppo:$ID"
CID=$(cat "$JOB/container.id")
SUDO=()
if ! docker info >/dev/null 2>&1; then sudo -v; SUDO=(sudo -n); fi
"${SUDO[@]}" docker logs -f --tail 20 "$CID"
"${SUDO[@]}" docker stats --no-stream "$CID"
# 需要临时让核时执行，恢复时再执行下一行
# "${SUDO[@]}" docker pause "$CID"
# "${SUDO[@]}" docker unpause "$CID"
# 确定要提前结束时先解除暂停，再执行
# "${SUDO[@]}" docker stop -t 15 "$CID"
```

暂停保留内存和进程，但跨越 RPC 截止时间可能触发超时，恢复后看日志。提前停止可能没有完整包，脚本未实现断点续训。正常结束后检查完成状态、归属和包可读性。

```bash
"${SUDO[@]}" docker inspect -f '{{.State.Status}} {{.State.ExitCode}}' "$CID"
BUNDLE="$JOB/runs/formal_01_bundle.tar.gz"
tar -tzf "$BUNDLE" >/dev/null && sha256sum "$BUNDLE" && du -h "$BUNDLE"
find "$JOB/runs" \( ! -uid "$(id -u)" -o ! -gid "$(id -g)" \) -print
```

预期状态为 `exited 0`，find 无输出。用 ToDesk 取走压缩包，在接收端执行 `sha256sum formal_01_bundle.tar.gz`。以下清理只用于已取回且校验一致的成功任务，单独执行。输入**接收端**的哈希，核对本次独有的目录标记、容器标签和镜像 ID。任何不符都停止，不能用 sudo 删除目录。

```bash
(
  set -euo pipefail
  cd "$HOME"
  [[ $JOB == "$HOME/sentry_job" && ! -L $JOB && -O $JOB && $ID =~ ^m53-[0-9a-f-]{36}$ ]]
  [[ $(cat "$JOB/.m53-job") == "$ID" && $IMAGE == "sentry-rl-ppo:$ID" && $CID =~ ^[0-9a-f]{64}$ ]]
  read -rp '接收端结果包 SHA-256 ' RECEIVED
  printf '%s  %s\n' "$RECEIVED" "$JOB/runs/formal_01_bundle.tar.gz" | sha256sum -c -
  if ((${#SUDO[@]})); then sudo -v; fi
  [[ $("${SUDO[@]}" docker inspect -f '{{index .Config.Labels "sentry.job"}} {{.State.Status}} {{.State.ExitCode}}' "$CID") == "$ID exited 0" ]]
  [[ $("${SUDO[@]}" docker image inspect -f '{{.Id}}' "$IMAGE") == "$(cat "$JOB/image.id")" ]]
  "${SUDO[@]}" docker rm "$CID"
  "${SUDO[@]}" docker image rm --no-prune "$IMAGE"
  rm -r --one-file-system -- "$JOB"
)
```

只删除自己的容器、唯一镜像标签和此次独占的 `~/sentry_job`。禁止运行 `docker system prune -a` 或清理共享构建缓存。路线 B 可能留下 BuildKit 管理的缓存，系统与 Docker 审计日志也可能保留。对宿主机残留要求严格时选 A。

## 4. 排障速查

| 情况 | 处理 |
|---|---|
| 1. `sudo docker` 后出现 root 属主 | 先在普通用户终端取 HOST_UID/HOST_GID，只提升 Docker 客户端。检查 daemon 是否为 rootless 或配置了 userns 映射。预检属主不符立即停，不批量 chown 共享路径。 |
| 2. COPY 找不到 simulation | 根 `.dockerignore` 排除了 simulation。检查源码齐全，从根目录执行 `DOCKER_BUILDKIT=1 docker build -f sentry_rl_ppo/Dockerfile ... .`，sudo 时把 env 放到 sudo 后，确认同目录的 Dockerfile.dockerignore 生效。 |
| 3. 拉取镜像、apt、crates.io 或 pip 超时 | 用 B 的对应 `--build-arg`，镜像仓库与软件源分开配置。网络受限改用 A 的 docker save/load，不修改宿主机 daemon、DNS 或软件源。 |
| 4. `can't start new thread`、`Resource temporarily unavailable`、`Too many open files` | 查看 `docker stats` 的 PIDS 和 `docker exec "$CID" sh -c 'ulimit -n; cat /sys/fs/cgroup/pids.current'`。检查 4096 PID 和 65536 句柄参数，必要时降并行。 |
| 5. 宿主机挂载报 PermissionError | 普通用户先 `mkdir -p "$JOB/runs"`，用 `stat -c '%u:%g %a' "$JOB/runs"` 检查写权限。镜像内 1777 会被挂载点权限覆盖，避免让 `-v` 自动创建目录。 |
| 6. `Bus error`、`No space left` 或 overlay2 写放大 | 默认 /dev/shm 可能只有 64 MB，宿主机 31G 不会直接继承。用 `docker exec "$CID" df -h /dev/shm /tmp` 查看，保持 `--shm-size=2g` 与 4g tmpfs。HOME、XDG、Matplotlib 缓存都在 /tmp。 |
| 7. ToDesk 断开后停止推进 | 看 `systemd-inhibit --list` 和 `wait.log`。锁在 docker wait 存活期间有效。权限不足由机主处理，保持登录，不改 GNOME 全局电源配置。 |
| 8. 其他重负载引发策略 2.0s RPC 超时 | `docker logs --tail 200 "$CID"` 查 timeout、worker startup failed、诊断异常。可短时 pause/unpause 让核，恢复后检查日志。若已失败，保留结果并换新容器名、标签，在空闲时用 `--n-envs 12` 重跑，未实现自动续训。 |

参考 [Docker 构建上下文](https://docs.docker.com/build/concepts/context/)、[运行参数](https://docs.docker.com/reference/cli/docker/container/run/)、[离线导入](https://docs.docker.com/reference/cli/docker/image/load/)、[systemd-inhibit](https://man7.org/linux/man-pages/man1/systemd-inhibit.1.html)、[Cargo sparse 索引](https://doc.rust-lang.org/cargo/reference/registries.html)、[清华 Debian 镜像](https://mirrors.tuna.tsinghua.edu.cn/help/debian/)及 [PyPI 镜像](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/)。

## 5. 选模、交付和本地复核

每个 `seed_*` 保留 `untrained_step0.zip`、`best_shaped.zip`、`best_v1.zip`、`best.zip`、`final.zip` 与训练日志。`best.zip` 跟随塑形验证分，跨种子只比较这三个检查点保存步的官方 `eval_v1`。测试集不参与选模。`evaluation_420s/` 包含跨种子统计、逐局 CSV、血量探针和图表。`SERVER_RUN_MANIFEST.json` 记录运行参数、版本、选模和除清单外的逐文件 SHA-256。只在自己的开发电脑上解压与重绘，以下命令无需在 nuc2 执行。

```bash
mkdir -p sentry_rl_ppo/runs
test ! -e sentry_rl_ppo/runs/formal_01 && tar -xzf formal_01_bundle.tar.gz -C sentry_rl_ppo/runs
xdg-open sentry_rl_ppo/runs/formal_01/demos/trained_420s/demo_replay.html
```

### 正式训练轮数

420 秒赛制下，每轮 rollout 从每个环境采集 84 步，满时对局可在一轮内覆盖开局、中期和后期。若比赛提前结束，环境会重置并继续采样，实际局数以日志为准。每轮采集后进行一次 PPO 更新，含多个梯度更新。批大小取能整除每轮步数且不超过 128 和每轮步数一半的最大整数。

更新轮数按预算除以每轮步数向上取整。每隔 `max(2, updates // 10)` 轮验证一次，末轮未落在间隔上时补验一次。下表使用 40,320 步预算，验证次数不含训练前基线。

| 并行环境 | n_steps | batch_size | 每轮步数 | 更新轮数 | 验证间隔（轮） | 验证次数 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 84 | 84 | 168 | 240 | 24 | 10 |
| 4 | 84 | 112 | 336 | 120 | 12 | 10 |
| 6 | 84 | 126 | 504 | 80 | 8 | 10 |
| 8 | 84 | 112 | 672 | 60 | 6 | 10 |
| 10 | 84 | 120 | 840 | 48 | 4 | 12 |
| 12 | 84 | 126 | 1,008 | 40 | 4 | 10 |
| 14 | 84 | 98 | 1,176 | 35 | 3 | 12 |
| 16 | 84 | 112 | 1,344 | 30 | 3 | 10 |

14 个环境时，SB3 会补齐第 35 轮，实际采集 41,160 步，折合 490 场满时对局。表中其他并行度均恰好采集 40,320 步。

在服务器上做 180 秒快速实验时，可用 `--duration 180 --total-timesteps 30720` 恢复原有短局参数，按并行度选择 64、48 或 32 步，每 4 轮验证并补齐末轮。

### 四方同种子回放

默认正式训练生成 `demos/untrained_step0_420s`、`demos/masked_random_420s`、`demos/heuristic_420s` 和 `demos/trained_420s`。四套回放均使用对局种子 10001，每套可离线打开 `demo_replay.html`。训练前后两个模型来自同一获选训练种子。

420 秒赛制只导出这四套回放。较短的正式实验默认额外导出 `demos/trained_420s_full_match`，可用 `--skip-420s-demo` 跳过这套额外演示。冒烟模式只生成四套 `_30s` 回放。

查看 `evaluation_420s/visual_before_after.png` 可对照四条哨兵轨迹。颜色表示时间，圆点为起点，星号为终点。图中列出官方回报、塑形回报、成功到达步数、射击发数、平均动作熵和存活率。脚本优先解码 HTML 中的 10 Hz 物理帧，缺帧时标注并使用决策采样点。单局结果仅用于观察行为，整体表现请以独立测试集统计为准。

从保留的回放重新绘图无需启动仿真。请按下列顺序传入目录。

```bash
RUN=sentry_rl_ppo/runs/formal_01
.venv/bin/python sentry_rl_ppo/plot_visual_comparison.py \
  --dirs "$RUN"/demos/{untrained_step0,masked_random,heuristic,trained}_420s \
  --output "$RUN/evaluation_420s/visual_redrawn.png"
```

单个 HTML 可在现代浏览器离线打开。若要现场更换种子，使用具备原版引擎及依赖的本地仓库，读取清单中选出的模型。无头机器去掉 `--open`。

```bash
export PYTHONPATH="$PWD:$PWD/sentry_decision_ws/rl_foundation/src:$PWD/sentry_decision_ws/src/sentry_arena"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN=sentry_rl_ppo/runs/formal_01
MODEL=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_model"])' "$RUN/SERVER_RUN_MANIFEST.json")
.venv/bin/python -u sentry_rl_ppo/demo_sentry.py --model "$RUN/$MODEL" --seed 11001 \
  --duration 60 --output-dir sentry_rl_ppo/runs/live_11001 --open
```

### 本地开发者可选的 Git 交付

先核对自己的 GitHub 远端和当前分支。下面的 `--only` 保留索引中其他已暂存的修改。推送前检查本分支待推送的历史，并确认远端可写且可发布。

```bash
git remote -v
git status --short
git check-ignore sentry_rl_ppo/.cache/ sentry_rl_ppo/runs/ sentry_rl_ppo/tmp_test/
git add sentry_rl_ppo/ INDEPENDENT_PROJECT_REVIEW.md
git diff --cached --stat -- sentry_rl_ppo/ INDEPENDENT_PROJECT_REVIEW.md
git commit --only -m "Package RMUC sentry PPO training and offline replay" -- sentry_rl_ppo/ INDEPENDENT_PROJECT_REVIEW.md
git push -u origin HEAD
```

**先核对 Arena 基线。** 上述提交不会带上未跟踪的 `sentry_decision_ws/`，也不会包含其他目录里尚未提交的仿真改动。当前工作区有这两类差异。目标机临时克隆必须已经包含全部配套源码。如有缺失，用路线 A 在本地完整工作区构建。

```bash
# 本地核对当前提交与工作区差异
git ls-files sentry_decision_ws/rl_foundation/src/sentry_rl/decision.py simulation/nav_lab.rs
git status --short -- sentry_decision_ws/ simulation/ rmuc_arena/ config/
```
