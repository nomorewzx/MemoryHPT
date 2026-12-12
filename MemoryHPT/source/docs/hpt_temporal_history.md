# SO100/PingTi HPT 双相机、Joint Load 与 Temporal History 设计及使用指南

本文档描述当前仓库中的 SO100/PingTi 单臂 joint-space 模仿学习策略，包括：

- 双相机、joint position、joint load 输入；
- HPT Base（16 blocks）与 HPT 64-block；
- current observation only 与 causal history-8/history-16；
- flow-matching 100-step action-chunk head；
- 训练命令、checkpoint schema 与 receding rollout 参数的对应关系。

本文中的 rollout 示例以物理 SO100 follower 为准。物理 PingTi follower 的同步基线使用
`egomimic/robot/pingti_hpt_joint_receding_rollout.py`，temporal-history 异步版本使用
`egomimic/robot/pingti_hpt_joint_receding_rollout_async_resnet.py`；不要混用两种机器人的 calibration namespace。

悬挂杏子任务的训练、rollout 原始结果和消融状态统一记录在
[memoryhpt_apricot_experiment_log.md](memoryhpt_apricot_experiment_log.md)。

## 1. 设计目标

目标任务包含悬挂水果等动态目标。一次不成功的接近会使目标产生明显摆动，单帧图像无法区分“当前位置相同、速度方向不同”的状态。因此，history 变体使用过去真实观测与真实执行动作，隐式估计目标的运动相位、速度趋势和机器人自身对目标造成的扰动。

设计遵循以下原则：

1. **因果性**：决策时刻 `t` 只能使用 `t` 及以前的观测，以及 `t-1` 及以前实际执行的动作。
2. **视觉 history 不重复编码**：rollout 每个控制 step 只编码新到达的两张图像，将视觉 feature 放入 checkpoint 指定长度的 cache；query 时复用 cache。
3. **固定 memory 长度**：8/16 步、多模态 history 经过 Perceiver-style TemporalMemory 压缩为固定数量的 token，HPT trunk 的输入长度不会随 history 长度线性增长。
4. **保持 action head 不变**：current-only/history、Base/64-block 都使用相同的 100-step、6D joint flow-matching head，便于公平比较。
5. **训练与 rollout schema 一致**：相机、joint load、history action 和归一化统计均由 checkpoint 保存的 schema 决定；rollout 只提供对应的真实传感器数据。

## 2. 模型输入、监督与输出

每个真实时刻的 observation 为：

| 模态 | 原始 key | 形状 | 含义 |
| --- | --- | --- | --- |
| Top RGB | `observations.images.front_img_1` | `[3,H,W]` | 固定/正面相机 |
| Wrist RGB | `observations.images.front_img_2` | `[3,H,W]` | 腕部相机 |
| Joint position | `observations.state.joint_pos` | `[6]` | 5 个 arm joints + gripper |
| Joint load | `observations.state.joint_load` | `[6]` | 5 个 arm joints + gripper 的 `Present_Load` |
| Executed action history | `observations.history.actions_joint` | `[T,6]` | 真实发送/安全裁剪后的历史 joint command |

策略输出：

```text
actions_joint: [100, 6]
              100 个 flow-matching action steps
              × (5 arm joints + gripper)
```

### 2.1 三种容易混淆的 horizon

| 名称 | 当前值 | 所在位置 | 作用 |
| --- | ---: | --- | --- |
| 原始真实 action horizon | 30 | `So100SingleArm.ACTION_HORIZON_REAL` | dataset 在时刻 `t` 读取的真实未来命令范围 |
| 训练/预测 action chunk | 100 | dataset `chunk_length`、FM `action_horizon`、`act_seq` | 原始 30 步被线性插值为 100 步，FM head 训练和预测 `[100,6]` |
| HPT learned action tokens | 64 | `trunk.action_horizon` | HPT trunk 内部用于提取 action-conditioned representation 的 token 数；不是机器人要执行的 64 步 |
| Rollout resample length | 例如 30 | `--resampled-action-len` | 将模型 `[100,6]` 再插值为本轮控制使用的序列 |
| 每轮实际执行步数 | 例如 25 | `--query-frequency` | action queue 执行多少个 control steps 后重新 query |

不要因为 `trunk.action_horizon=64` 而给 rollout 传 `--action-horizon 64`。对于当前 FM checkpoint，应省略 `--action-horizon`，让 rollout 从 checkpoint 读取 100。

## 3. 改动后的模型架构

```mermaid
flowchart TB
    subgraph OBS["每个真实时刻 t 的 observation"]
        TOP["Top RGB"]
        WRIST["Wrist RGB"]
        Q["joint_pos: 6D"]
        LOAD["joint_load: 6D"]
        U["已执行 action: 6D<br/>仅 history memory 使用"]
    end

    TOP --> RT["ResNet-18<br/>D=256 spatial features"]
    WRIST --> RW["ResNet-18<br/>D=256 spatial features"]
    Q --> EQ["MLP embedding<br/>D=256"]
    LOAD --> EL["MLP embedding<br/>D=256"]
    U --> EU["MLP embedding<br/>D=256"]

    RT --> ST["Top MLPPolicyStem<br/>cross-attention → 16 latents"]
    RW --> SW["Wrist MLPPolicyStem<br/>cross-attention → 16 latents"]
    EQ --> SQ["Joint-pos stem<br/>→ 16 latents"]
    EL --> SL["Joint-load stem<br/>→ 16 latents"]
    EU --> SU["History-action stem<br/>→ 16 latents"]

    ST --> CURRENT["最新 observation tokens<br/>4 modalities × 16 = 64 tokens"]
    SW --> CURRENT
    SQ --> CURRENT
    SL --> CURRENT

    ST --> HIST["过去 16 步 modality tokens<br/>+ time embedding<br/>+ modality embedding<br/>+ validity masks"]
    SW --> HIST
    SQ --> HIST
    SL --> HIST
    SU --> HIST

    HIST --> TM["TemporalMemory × 2 layers<br/>cross-attn → latent self-attn → MLP"]
    TM --> MEM["固定 memory tokens<br/>Base history: 16<br/>64-block history: 8"]

    AT["64 learned action tokens"] --> CONCAT
    CURRENT --> CONCAT["Token concat"]
    MEM -. "history checkpoint only" .-> CONCAT

    CONCAT --> HPT["HPT Transformer trunk<br/>D=256, 8 heads<br/>Base: 16 blocks<br/>Scale: 64 blocks"]
    HPT --> POST["action-token postprocessing<br/>global condition"]

    NOISE["Gaussian action noise<br/>[B,100,6]"] --> FM
    TIME["flow time t"] --> FM
    POST --> FM["Flow-matching CrossTransformer<br/>6 blocks, hidden=128, 4 heads"]
    FM --> EULER["10 Euler integration steps"]
    EULER --> OUT["joint action chunk<br/>[B,100,6]"]
```

### 3.1 Current-only 与 history16 的差异

| 变体 | HPT trunk blocks | Observation history | TemporalMemory | Trunk 总 token 数 |
| --- | ---: | ---: | ---: | ---: |
| Base current-only | 16 | 1 | 无 | `64 current obs + 64 action = 128` |
| 64-block current-only | 64 | 1 | 无 | `128` |
| Base history16 | 16 | 16 | 16 memory tokens | `64 + 16 + 64 = 144` |
| 64-block history16 | 64 | 16 | 8 memory tokens | `64 + 8 + 64 = 136` |

History action 是 `memory_only_modalities`：它进入 TemporalMemory，但不会作为单独的“当前 action token”直接拼入 HPT trunk。

### 3.2 Causal history 对齐

在决策时刻 `t`：

| 输入 | 窗口 |
| --- | --- |
| 图像、joint position、joint load | `o[t-15:t+1]`，即 `o[t-15] ... o[t]` |
| 已执行命令 | `u[t-16:t]`，即 `u[t-16] ... u[t-1]` |
| 当前监督 action chunk | 从 `u[t]` 开始 |

episode 开头：

- observation 使用第一帧左填充，但 `history_pad_mask=False`，TemporalMemory 不把填充值视为真实 history；
- action 使用零左填充，并由 `history_action_pad_mask=False` 屏蔽；
- 第一时刻只有当前 observation 有效，历史 action 有效数量为 0。

因此模型不会在训练时看到未来动作，也不会在 rollout 时把尚未执行的 action chunk 当作真实历史。

## 4. Receding rollout 数据流

```mermaid
flowchart TB
    START["control tick t"] --> READ["LeRobot get_observation()"]
    READ --> IMG["top RGB + wrist RGB"]
    READ --> STATE["5 joints + gripper"]
    READ --> FORCE["6 × Present_Load<br/>use_force_proxy"]

    IMG -. "copy/enqueue" .-> VIDEO["异步双路 MP4 writer"]

    IMG --> CKPT{history checkpoint?}
    STATE --> CKPT
    FORCE --> CKPT

    CKPT -- "否: current-only" --> CURRENT["保留当前 raw observation<br/>非 query step 不执行视觉编码"]
    CKPT -- "是: history16" --> CACHE["每个 control step 同步执行<br/>两张新图 ResNet 编码<br/>缓存 feature + raw joint/load"]
    CACHE --> HCACHE["GPU visual feature deque, maxlen=16<br/>CPU/raw state and executed-action deque"]

    CURRENT --> QUERY{需要重新 query?<br/>step % Q == 0 或 queue 为空}
    HCACHE --> QUERY
    QUERY -- "否" --> POP["从 action queue 取下一步"]
    QUERY -- "是" --> BUILD["current-only: 编码当前两张图<br/>history16: cached features + masks + action history"]
    BUILD --> MODEL["HPT + optional TemporalMemory<br/>+ FM inference"]
    MODEL --> P100["预测 [100,6]"]
    P100 --> RESAMPLE["线性 resample 到 R steps"]
    RESAMPLE --> BLEND["与上一 chunk 未执行 tail<br/>blend 前 B steps"]
    BLEND --> QUEUE["选取 start : start+Q<br/>写入 action queue"]
    QUEUE --> POP

    POP --> SAFE["joint limit / max delta / gripper safety clip"]
    SAFE --> SEND["robot.send_action()"]
    SEND --> ACCEPTED["机器人 API 返回的实际 command<br/>否则使用 safety-clipped fallback"]
    ACCEPTED --> HREC{history checkpoint?}
    HREC -- "是" --> ACTCACHE["record_executed_action()<br/>加入 causal action history"]
    HREC -- "否" --> LOG
    ACTCACHE --> LOG["JSONL latency / action / safety log"]
    LOG --> NEXT["下一个 control tick"]
```

### 4.1 当前实现的计算与延迟特性

- **Current-only checkpoint**：只在 query step 编码两张当前图像；非 query step 直接复用 action queue。
- **History16 checkpoint**：每个 control step 同步编码两张新图像，保证 16-step history 中每一步都有视觉 feature。当前未实现单独的 background encoder process。
- **History query**：不会重新运行过去 32 张图像的 ResNet；只对已缓存 feature 运行 modality stems、TemporalMemory、HPT trunk 和 FM head。
- 640×480 输入下，两相机 16 帧的 ResNet feature cache 约为 4.7 MiB（bf16/fp16）或 9.4 MiB（fp32），不含模型参数和临时 activation。
- `history_encode_ms` 记录每个 step 的增量视觉编码时间；`inference_ms` 记录 query 时 TemporalMemory + HPT + FM；`loop_ms` 是控制循环端到端时间。
- 异步录像线程不执行模型计算；控制线程仍需复制图像并入队。队列满时丢录像帧，不阻塞控制。

`--query-frequency` 的名字容易产生误解：它表示“执行多少个 control steps 后重新 query”，不是 Hz。若 `--frequency 30 --query-frequency 25`，理想 query rate 约为 `30/25 = 1.2 Hz`，实际还会受到同步推理耗时影响。

### 4.2 `Q / R / B` 的关系

令：

- `Q = --query-frequency`：每轮选入 queue、计划执行的步数；
- `R = --resampled-action-len`：100-step 输出重采样后的长度；
- `B = --rollout-blend-steps`：新 chunk 开头与上一 chunk tail 混合的步数；
- `S = --action-start-index`：从重采样序列哪个 index 开始执行。

必须满足：

```text
S + Q <= R
如果 B > 0，则 S + Q < R
有效 blend steps <= R - (S + Q)
```

当前示例：

```text
S=0, Q=25, R=30, B=5
predict 100 → resample 30 → 用上一轮未执行的 5-step tail 做 blend
→ queue 新计划的前 25 步 → 执行 25 步 → 再 query
```

在 joint mode 下，`--rollout-blend-dims pose` 实际混合前 5 个 arm joint，gripper 不混合；使用 `all` 才会同时混合 gripper。

## 5. 四个训练配置

| 训练 config-name | Model config | Blocks | History | Memory tokens | Micro batch | Grad accumulation | Effective batch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_zarr_pingti_right_arm_joint_load_dual_camera_scratch90k` | `..._dual_camera_base` | 16 | current-only | - | 24 | 1 | 24 |
| `train_zarr_pingti_right_arm_joint_load_dual_camera_64block_scratch90k` | `..._dual_camera_64block` | 64 | current-only | - | 12 | 1 | 12 |
| `train_zarr_pingti_right_arm_joint_load_dual_camera_history16_scratch90k` | `..._history16_base` | 16 | 16 | 16 | 2 | 12 | 24 |
| `train_zarr_pingti_right_arm_joint_load_dual_camera_history16_64block_scratch90k` | `..._history16_64block` | 64 | 16 | 8 | 1 | 12 | 12 |

数据配置注意：Base current-only 和两个 history16 config 使用 `...dual_camera_train_only`；当前 64-block current-only config 使用带 train/valid split 的 `...dual_camera`，但 trainer 又设置了 `limit_val_batches=0`。若要做严格的架构 A/B，对四个 config 应显式使用相同的数据根目录、episode split、filter 和 sampling 权重。

四者共同使用：

- `embed_dim=256`，8-head HPT trunk；
- 两个独立 ResNet-18 camera encoders；
- 每个 modality stem 使用 16 个 cross-attention latents；
- AdamW，`lr=1e-4`，`weight_decay=1e-4`；
- CosineAnnealingLR，90k config 的 `T_max=90000`；
- bf16、单 GPU、checkpoint 每 5000 steps；
- quantile normalization；
- flow-matching head：100-step、6D joint action、10 inference steps。

## 6. 训练命令

先激活仓库环境并指定 Zarr 数据根目录：

```bash
source emimic/bin/activate

export PINGTI_HPT_JOINT_LOAD_ZARR_ROOT=/absolute/path/to/pingti-zarr-root
```

如果在仓库规定的 Slurm 环境上训练，先申请 GPU：

```bash
salloc -p rl2-lab -A rl2-lab --gres=gpu:a40:1 -c 12 --mem=30G
```

### 6.1 Base current-only

```bash
python egomimic/trainHydra.py \
  --config-name=train_zarr_pingti_right_arm_joint_load_dual_camera_scratch90k
```

### 6.2 64-block current-only

```bash
python egomimic/trainHydra.py \
  --config-name=train_zarr_pingti_right_arm_joint_load_dual_camera_64block_scratch90k
```

### 6.3 Base history16

```bash
python egomimic/trainHydra.py \
  --config-name=train_zarr_pingti_right_arm_joint_load_dual_camera_history16_scratch90k
```

### 6.4 64-block history16

```bash
python egomimic/trainHydra.py \
  --config-name=train_zarr_pingti_right_arm_joint_load_dual_camera_history16_64block_scratch90k
```

### 6.5 精确复现当前 Base 15k swing checkpoint

当前 checkpoint：

```text
logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_scratch15k_2026-07-26_15-54-32/checkpoints/step_15000.ckpt
```

它使用 Base current-only 90k config，并通过 Hydra override 改为 15k：

```bash
python egomimic/trainHydra.py \
  --config-name=train_zarr_pingti_right_arm_joint_load_dual_camera_scratch90k \
  trainer.max_steps=15000 \
  model.scheduler.T_max=15000 \
  callbacks.model_checkpoint.every_n_train_steps=2500 \
  description=hpt_fm_so100_pick_apricot_swing_dual_camera_base_scratch15k
```

### 6.6 Resume 与仅加载权重

完整恢复 Lightning global step、optimizer、scheduler 和 trainer state：

```bash
python egomimic/trainHydra.py \
  --config-name=<same-config-name> \
  ckpt_path=/absolute/path/to/last.ckpt
```

`trainer.max_steps` 是恢复后的总 global step 上限，不是“再训练多少步”。

只加载模型权重并开始一个新的训练 run：

```bash
python egomimic/trainHydra.py \
  --config-name=<target-config-name> \
  init_from_checkpoint=/absolute/path/to/step_N.ckpt
```

从 current-only 初始化 history 模型时会新增 TemporalMemory 和 history-action stem，因此需要：

```bash
init_from_checkpoint_strict=false
```

同一架构初始化时保持默认 `true`。不要同时设置 `ckpt_path` 和 `init_from_checkpoint`。

## 7. 训练参数到 checkpoint/rollout 参数的映射

| 训练参数或 schema | 写入 checkpoint 后决定什么 | Rollout 应如何设置 |
| --- | --- | --- |
| `ac_keys.so100_singlearm=actions_joint` | 输出是 6D joint action | 必须 `--action-representation joint` |
| `front_img_1` | 需要 top camera | `--camera INDEX --camera-key front` |
| `front_img_2` | 需要 wrist camera | 必须提供 `--wrist-camera INDEX`；脚本缺失时启动前报错 |
| `joint_pos` | 当前 5 joints + gripper | SO100 source 自动读取 |
| `joint_load` | 需要 6D `Present_Load` | `--use-force-proxy`；默认 `None` 时脚本根据 checkpoint 自动启用 |
| `temporal_memory.enabled=false` | current-only checkpoint | Rollout 自动只使用当前 obs；不存在 history 开关 |
| `temporal_memory.enabled=true` | history checkpoint | Rollout 自动建立 observation/action cache；无需 `--history16` |
| `history_horizon=16` | cache/window 长度 | 从 checkpoint 自动读取；rollout 没有独立 history-length 参数 |
| `num_memory_tokens=16/8` | HPT 追加 memory token 数 | 从 checkpoint 加载，无 rollout 参数 |
| `trunk.num_blocks=16/64` | HPT 深度 | 从 checkpoint 加载，无 rollout 参数 |
| `trunk.action_horizon=64` | HPT 内部 learned action tokens | 从 checkpoint 加载；不要映射成执行 64 步 |
| FM `action_horizon=100` | 模型输出 `[100,6]` | 默认从 checkpoint 读取；通常不要传 `--action-horizon` |
| FM `num_inference_steps=10` | 每次 query 的 flow integration 次数 | 从 checkpoint 加载，无 CLI override |
| `norm_mode=quantile` 与训练 norm stats | observation/action 归一化 | checkpoint 自带；rollout 不重新估计 |
| `trainer.precision=bf16` | 训练数值精度 | rollout 推荐 `--precision bf16`，但不是 schema 限制 |
| `trainer.max_steps` | 训练终止 global step | 与 rollout 无关，只影响选择哪个 checkpoint step |
| batch/gradient accumulation | 优化统计和显存 | 与 rollout 参数无直接对应 |

### 7.1 如果把 history16 改成 history10

不能只改一个 `history_horizon`。训练时至少要同步：

```bash
model.robomimic_model.trunk.observation_horizon=10 \
model.robomimic_model.trunk.temporal_memory.history_horizon=10 \
data.train_datasets.so100_singlearm.resolver.key_map.history_horizon=10
```

如果配置包含 validation dataset，还要同步对应的 `data.valid_datasets...resolver.key_map.history_horizon`。

推荐建立新的 model/data/train YAML，而不是在长命令中永久维护这些 override。训练出的 checkpoint 会保存 `history_horizon=10`，rollout 自动使用过去 10 步，不需要新增 rollout 参数。

### 7.2 如果修改 action chunk 100

必须同时保持下列参数一致：

```text
data...transform_list.chunk_length
model...head_specs.so100_singlearm.action_horizon
model...head_specs.so100_singlearm.model.act_seq
```

Rollout 应继续省略 `--action-horizon`，从 checkpoint 读取新值。`--resampled-action-len` 仍是独立的部署参数。

## 8. Checkpoint 到 rollout 的选择规则

| Checkpoint 类型 | 是否需要两路相机 | 是否读取 load | 是否使用 history | Rollout 特殊参数 |
| --- | --- | --- | --- | --- |
| Base current-only | 是 | 是 | 否 | `--action-representation joint --wrist-camera ...` |
| 64-block current-only | 是 | 是 | 否 | 与 Base 相同；blocks 自动从 ckpt 加载 |
| Base history16 | 是 | 是 | 是，16 steps / 16 memory tokens | 与 current-only 相同；history 自动启用 |
| 64-block history16 | 是 | 是 | 是，16 steps / 8 memory tokens | 与 current-only 相同；history 自动启用 |

同一个 history16 checkpoint 不能在 rollout 时真正切换为 current-only：关闭 cache 会改变模型输入分布和结构。要比较 history16 与 current-only，应训练/选择两个对应 checkpoint，并保持相机、数据、rollout `Q/R/B`、安全限制等其他条件一致。

当前 `step_15000.ckpt` 属于 **Base current-only**：它需要双相机和 joint load，但不会创建 history cache。

## 9. SO100 rollout 命令模板

当前已验证的 Base 15k checkpoint：

```bash
CKPT=/home/zxwang/repos/fork_egoverse/EgoVerse/logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_scratch15k_2026-07-26_15-54-32/checkpoints/step_15000.ckpt
CALIB=/home/zxwang/.cache/huggingface/lerobot/calibration/robots/so_follower/my_awesome_follower_arm.json

python egomimic/robot/so100_hpt_receding_rollout.py \
  --checkpoint "$CKPT" \
  --action-representation joint \
  --port /dev/ttyACM0 \
  --calibration-file "$CALIB" \
  --camera-type opencv \
  --camera 0 \
  --camera-key front \
  --wrist-camera 2 \
  --wrist-camera-key wrist \
  --camera-width 640 \
  --camera-height 480 \
  --camera-fps 30 \
  --camera-fourcc MJPG \
  --frequency 30 \
  --query-frequency 25 \
  --resampled-action-len 30 \
  --rollout-blend-steps 5 \
  --rollout-blend-dims pose \
  --action-start-index 0 \
  --max-steps 2700 \
  --max-joint-delta-deg 10.0 \
  --joint-limit-margin-deg 1.5 \
  --max-gripper-delta 30.0 \
  --lerobot-max-relative-target 20.0 \
  --stuck-action warn \
  --stuck-window 30 \
  --post-rollout-hold-s 1.0 \
  --print-every 30 \
  --precision bf16 \
  --record-video
```

该命令默认 dry-run，不会发送 motor command。确认 calibration、相机方向、joint readback、安全阈值和预测范围后，再添加：

```bash
--enable-motors
```

注意：

- `my_awesome_follower_arm.json` 必须确实属于当前物理 SO100；不要把 PingTi 的 `bimanual_pingti_follower_right` calibration ID 直接用于 `so_follower`。
- 两路相机的训练输入是 RGB；当前 LeRobot source 配置 `ColorMode.RGB`，通常不要额外传 `--bgr-to-rgb`。
- `/dev/video2` 在 640×480 YUYV 下只支持 25 FPS，而 MJPG 支持 30 FPS，因此应传 `--camera-fourcc MJPG`。
- load checkpoint 会自动启用 force proxy；也可以显式传 `--use-force-proxy`。若显式传 `--no-use-force-proxy`，脚本会拒绝 load checkpoint。
- 更换为 64-block 或 history16 checkpoint 时，只需替换 `CKPT`。不要手工传 blocks、memory tokens 或 history length。

### 9.1 Temporal History 的独立 async-ResNet rollout

为了保留同步实现用于严格 A/B，对应的异步方案使用独立入口：

```text
egomimic/robot/so100_hpt_receding_rollout_async_resnet.py
```

它复用同步脚本完全相同的 robot source、action queue、resample/blend、safety、logging
和 video 逻辑，只替换 temporal-history policy 的 observation-record 路径：

```text
control thread                  ResNet worker
--------------                  -------------
observe                         dequeue observation
put_nowait(observation)   -->   preprocess + H2D
execute next action             top/wrist ResNet18
                               append encoded history
```

非 query step 不等待 worker。query step 会等待本步最新双相机 feature ready，然后继续在
control thread 同步执行 TemporalMemory + HPT + FM；因此这是“方案 A”，尚未异步 policy
query。

使用 History8/History16 checkpoint 时，将同步命令中的脚本名替换为：

```bash
python egomimic/robot/so100_hpt_receding_rollout_async_resnet.py \
  --checkpoint "$HISTORY_CKPT" \
  --action-representation joint \
  --port /dev/ttyACM0 \
  --calibration-file "$CALIB" \
  --camera-type opencv \
  --camera 0 \
  --camera-key front \
  --wrist-camera 2 \
  --wrist-camera-key wrist \
  --camera-width 640 \
  --camera-height 480 \
  --camera-fps 30 \
  --camera-fourcc MJPG \
  --frequency 30 \
  --query-frequency 25 \
  --resampled-action-len 30 \
  --rollout-blend-steps 5 \
  --rollout-blend-dims pose \
  --async-resnet-queue-size 8 \
  --async-resnet-query-timeout-s 2.0 \
  --max-steps 2700 \
  --precision bf16 \
  --record-video
```

该命令仍然默认 dry-run；物理验证完成后才添加 `--enable-motors`。

当前 OpenCV 和 offline source 每次返回新的 NumPy frame，默认
`--no-async-resnet-copy-images` 可以直接传递不可变引用，使 control-thread enqueue
开销最小。如果换成会原地复用 frame buffer 的 camera backend，应传
`--async-resnet-copy-images`。队列满时脚本不会阻塞 control thread，而是丢弃最老的
pending observation、保留最新 observation，并在结束 summary 中报告 `dropped`。为了避免 observation/action
history 时间错位，发生任何 drop 后下一次 query 会拒绝推理并安全退出；应增大 queue 或降低频率。

### 9.2 无机器人 async benchmark

独立脚本可以使用 History8/History16 checkpoint 和随机双相机图像模拟固定频率控制循环；该模式不会
打开 camera、serial port 或 motor：

```bash
python egomimic/robot/so100_hpt_receding_rollout_async_resnet.py \
  --checkpoint "$HISTORY_CKPT" \
  --action-representation joint \
  --device cuda \
  --precision bf16 \
  --camera-width 640 \
  --camera-height 480 \
  --frequency 30 \
  --query-frequency 25 \
  --async-resnet-queue-size 8 \
  --async-resnet-benchmark-warmup 5 \
  --async-resnet-benchmark-steps 75
```

在 RTX 5080 Laptop、随机初始化 Base History16、双路 480×640、BF16 下，同一个
75-step/30 Hz workload 的结果为：

| 指标 | 同步 policy | async-ResNet policy |
| --- | ---: | ---: |
| 每步 observation record / submit mean | 10.62 ms | 0.060 ms |
| 每步 observation record / submit median | 10.43 ms | 0.054 ms |
| 每步 observation record / submit P95 | 14.28 ms | 0.143 ms |
| control active-step median | 10.71 ms | 0.067 ms |
| control active-step P95 | 15.32 ms | 0.200 ms |
| query total mean | 61.57 ms | 67.19 ms |
| 75 steps deadline misses | 3 | 3 |
| async worker encode mean | — | 8.49 ms |
| async queue dropped frames | — | 0/75 |

3 次 deadline miss 都对应 query step，符合方案 A 的预期：非-query step 不再承担双相机
预处理/ResNet 延迟，但 query 仍同步阻塞，并额外等待最新帧约 8.93 ms。最终硬件判断应继续
对比 rollout JSONL 中的 `history_encode_ms`、`inference_ms` 和 `loop_ms`，随机模型数据只用于
性能基线。

### 9.3 PingTi History8 camera-only rollout

PingTi 保留同步入口用于 A/B，并新增独立异步入口：

```text
egomimic/robot/pingti_hpt_joint_receding_rollout_async_resnet.py
```

它与 SO100 async 版本共享同一个 non-blocking observation queue、ResNet worker 和
query barrier，但继续使用 PingTi follower、Present_Load、joint safety、双相机录像以及
默认保持 torque enabled 的 disconnect 行为。History horizon、stride 和 history modalities
均从 checkpoint 读取；不要用 queue size 表示 history 长度。

刚训练的 History8 camera-only checkpoint 使用如下模板：

```bash
CKPT=/home/zxwang/repos/fork_egoverse/EgoVerse/logs/pingti_hpt/hpt_fm_pingti_multi_apricot_dual_camera_base_history8_camera_only_scratch_equal_swing_epochs_mb16x2_ckpt6k/checkpoints/step_54000.ckpt

python egomimic/robot/pingti_hpt_joint_receding_rollout_async_resnet.py \
  --checkpoint "$CKPT" \
  --action-representation joint \
  --robot-type pingti_follower \
  --port /dev/ttyUSB0 \
  --robot-id bimanual_pingti_follower_right \
  --camera-type opencv \
  --camera 4 \
  --camera-key front \
  --wrist-camera 6 \
  --wrist-camera-key wrist \
  --camera-width 640 \
  --camera-height 480 \
  --camera-fps 30 \
  --camera-fourcc MJPG \
  --frequency 30 \
  --query-frequency 40 \
  --resampled-action-len 45 \
  --rollout-blend-steps 5 \
  --rollout-blend-dims pose \
  --action-start-index 0 \
  --no-use-history-actions \
  --async-resnet-queue-size 8 \
  --async-resnet-query-timeout-s 2.0 \
  --max-steps 2700 \
  --max-joint-delta-deg 10.0 \
  --joint-limit-margin-deg 1.5 \
  --max-gripper-delta 30.0 \
  --lerobot-max-relative-target 20.0 \
  --stuck-action warn \
  --stuck-window 30 \
  --post-rollout-hold-s 1.0 \
  --print-every 30 \
  --precision bf16 \
  --keep-torque-on-disconnect \
  --record-video
```

该命令默认 dry-run。确认相机方向、joint/load readback、预测值与 safety clipping 后才添加
`--enable-motors`。这个 checkpoint 是 camera-only history，所以显式传
`--no-use-history-actions`；current joint position 与 joint load 仍按 checkpoint schema 输入，
只是它们不进入过去 8 步的 TemporalMemory。

在本机 RTX 5080 Laptop、`lerobot_py312`、BF16、双路 640×480 随机图像下，用上述
`step_54000.ckpt` 做 75-step/30 Hz、`query-frequency=40` smoke benchmark：75/75 帧完成
encoding、`dropped=0`、queue 最大深度 1；control-thread submit median 为 0.046 ms，worker
encode median 为 6.32 ms，两次 query 平均 34.10 ms。两次 30 Hz deadline miss 都发生在
query step；该 benchmark 只验证执行路径与 queue 健康度，真实 camera/serial loop 延迟仍应
以 rollout JSONL 为准。

## 10. 推荐的对比实验

为了判断 history 是否确实帮助悬挂水果抓取，建议固定：

- 相同训练数据与采样权重；
- 相同 Base 或相同 64-block trunk；
- 相同训练 steps、effective batch、action head；
- 相同相机、joint load、归一化；
- 相同 rollout `frequency/Q/R/B` 与 safety thresholds；
- 相同初始摆动幅度区间和失败接近协议。

主要比较：

1. Base current-only vs Base history16：隔离 history 的收益；
2. 64-block current-only vs 64-block history16：验证更深 trunk 下 history 是否仍有效；
3. Base history16 vs 64-block history16：判断增加 trunk 深度是否值得额外延迟；
4. 按摆动速度/幅度分桶统计成功率，而不只看总成功率；
5. 同时记录 `history_encode_ms`、`inference_ms`、`loop_ms` 和录像丢帧数，区分策略收益与控制延迟副作用。

## 11. 关键代码与配置

- `egomimic/models/temporal_memory.py`：TemporalMemory layer 与固定 latent memory。
- `egomimic/algo/hpt.py`：多模态 stem、latest-token path、history masks、TemporalMemory/HPT 接线。
- `egomimic/rldb/embodiment/so100.py`：causal history window、padding、action offset `-1`。
- `egomimic/rldb/zarr/action_chunk_transforms.py`：30→100 joint action 插值与 history action transform。
- `egomimic/hydra_configs/model/hpt_bc_so100_singlearm_joint_load_dual_camera_*.yaml`：Base、64-block、history16 模型参数。
- `egomimic/hydra_configs/train_zarr_pingti_right_arm_joint_load_dual_camera_*.yaml`：四个训练入口。
- `egomimic/robot/so100_hpt_receding_rollout.py`：checkpoint schema 检测、双相机/load、history cache、resample/blend、安全与录像。
- `egomimic/robot/so100_hpt_receding_rollout_async_resnet.py`：独立方案 A；非阻塞 observation queue、双相机 ResNet worker 与 query barrier。
- `egomimic/robot/test_so100_hpt_receding_rollout_async_resnet.py`：async queue 顺序与 overflow 行为测试。
- `egomimic/robot/pingti_hpt_joint_receding_rollout.py`：物理 PingTi follower rollout。
- `egomimic/robot/pingti_hpt_joint_receding_rollout_async_resnet.py`：PingTi temporal-history 独立异步入口。
- `egomimic/robot/test_pingti_hpt_joint_receding_rollout_async_resnet.py`：PingTi 参数分流与 policy 注入测试。
