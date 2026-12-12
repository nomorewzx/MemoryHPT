# MemoryHPT 训练与推理指南

MemoryHPT 在 HPT 上加入因果视觉历史和可选目标条件。本项目只有一套可执行源码，位于 `egomimic/`；保留包名以兼容已有 checkpoint、Hydra 配置和导入路径。`MemoryHPT/` 是文档入口，不再保存源码副本或恢复补丁。

## 1. 安装与目录

从仓库根目录操作。先按[安装指南](../docs/installation.md)创建环境并运行 `python -m pip install -e .`。本地路径可通过根目录的 `.env.example` 配置：

```bash
cp .env.example .env
# 修改 .env 中的数据、checkpoint 和权重路径。
set -a
source .env
set +a
```

`.env` 不会自动加载。源码在 `egomimic/`，配置在 `egomimic/hydra_configs/`，说明与实验记录在 `docs/`，部署模板在 `deploy/`。数据、权重和校准文件需要自行准备，不随代码提供。

公开训练入口为 `memoryhpt_history8`、`memoryhpt_target`、`memoryhpt_cached`。完整环境变量说明见[配置指南](../docs/configuration.md)，数据字段见[数据约定](../docs/data.md)。

## 2. MemoryHPT 做了什么

默认介绍 **History8、camera-only、query-relative joint、HPT Base** 路径：

| 部分 | 当前实现 |
| --- | --- |
| 当前观测 | 双相机 RGB、6 维 joint position、6 维 joint load |
| 历史观测 | 含当前帧的 8 帧双相机历史；该配置不使用历史动作 |
| 视觉编码 | ResNet18 + modality stem |
| TemporalMemory | 2 层，将历史压缩为 16 个 memory tokens，维度 256 |
| HPT Base | 16 个 Transformer blocks，8 heads，64 个 learned action tokens |
| 可选目标条件 | 当前腕部图像上的 10 维目标描述，经 target stem 编成 token；不进入历史 memory |
| 动作头 | Flow Matching，预测 `[100, 6]` 动作 chunk，默认 10 步积分 |
| 执行方式 | chunk 重采样、短前缀执行、重新观测并规划 |

历史窗口只使用当前及过去的观测；episode 开头的补齐帧通过有效性 mask 屏蔽。模型内部 64 个 action tokens 与输出的 100 步动作是不同概念。

`actions_joint_query_delta` 的前 5 维为相对本次 query 关节位置的偏移，gripper 保持绝对值。推理必须使用匹配的动作表示，不能把相对动作当作绝对关节角。

目标条件为：

```text
[valid, cx, cy, w, h, age_s, vx, vy, vw, vh]
```

框坐标使用腕部图像归一化坐标，速度使用相应坐标单位/秒。无目标时输入全零，由 stem 切换到 learned NULL token；默认训练时对有效条件使用 25% dropout。目标条件是可选信息，因此同一个目标条件 checkpoint 可以运行 target-on 和 target-off 两种模式。

核心实现索引：

| 功能 | 文件 |
| --- | --- |
| 历史压缩 | [temporal_memory.py](../egomimic/models/temporal_memory.py) |
| HPT 集成及反事实损失 | [hpt.py](../egomimic/algo/hpt.py) |
| 可选目标 token | [models/target_condition.py](../egomimic/models/target_condition.py) |
| 数据适配与目标采样 | [rldb/zarr/target_condition.py](../egomimic/rldb/zarr/target_condition.py) |
| 缓存特征/原始图像双路径 | [precomputed_visual_features.py](../egomimic/models/precomputed_visual_features.py) |
| 在线目标获取与跟踪 | [online_apricot_target_tracker.py](../egomimic/robot/online_apricot_target_tracker.py) |

## 3. 环境和数据

以下命令均从仓库根目录运行，示例使用仓库下的相对路径，请按自己的文件位置修改。安装步骤见[安装指南](../docs/installation.md)，依赖统一由 `pyproject.toml` 定义。

先激活项目环境：

```bash
source emimic/bin/activate
```

如使用 Conda，请改用 `conda activate emimic`；不需要指定任何作者机器上的安装路径。

如果在 Slurm 集群上训练或测试训练，先按照所在集群的资源政策申请 GPU。

训练使用 episode 级 Zarr 数据，resolver 需要双相机、关节位置、关节负载、动作和 episode 元数据。数据字段映射由 `So100SingleArm.get_keymap(mode="joint_load_dual_camera")` 完成；不要直接把 LeRobot 原始目录当成 Zarr 根目录。已有数据转换与下载步骤见 [云训练说明](../docs/vast_training_operations.md) 和 [数据传输说明](../docs/oss_zarr_episode_transfer.md)。

推理还需要支持对应 PingTi/SO100 硬件的 LeRobot 环境、相机和校准文件。在线目标跟踪另需可用的 YOLO/Ultralytics、SAM2 及对应权重，不能仅凭训练依赖判断硬件推理环境已齐备。

## 4. 训练 History8 Base

```bash
export MEMORYHPT_DATA_ROOT=./data/joint-load-dual-camera

python -m egomimic.trainHydra \
  --config-name=memoryhpt_history8 \
  description=memoryhpt_history8_base \
  trainer.max_steps=60000 \
  data.train_dataloader_params.so100_singlearm.batch_size=4 \
  trainer.accumulate_grad_batches=8
```

该示例从头训练，有效 batch 为单卡 `4 × 8 = 32`。公开配置默认训练 60000 步，scheduler 周期自动跟随 `trainer.max_steps`。调整 micro-batch 时应同时考虑梯度累积。

该配置为 **train-only**，使用全部 episodes，关闭 validation。需要保留独立验证集时，应修改数据 split 和 trainer validation 设置，而不是只打开 `limit_val_batches`。

输出通常位于：

```text
logs/memoryhpt/memoryhpt_history8_base/
├── .hydra/                  # 实际运行配置
├── checkpoints/             # step_*.ckpt、last.ckpt
├── csv/                     # 指标
└── norm_stats/              # 归一化统计
```

实际路径以 `hydra.run.dir` 和运行输出为准。归一化统计也保存在 checkpoint 的 data schematic state 中。

断点续训使用同一模型/数据配置，并传入完整训练状态：

```bash
python -m egomimic.trainHydra \
  --config-name=memoryhpt_history8 \
  description=memoryhpt_history8_base_resume \
  ckpt_path=./logs/memoryhpt/memoryhpt_history8_base/checkpoints/last.ckpt \
  trainer.max_steps=60000 \
  data.train_dataloader_params.so100_singlearm.batch_size=4 \
  trainer.accumulate_grad_batches=8
```

`ckpt_path` 恢复 Lightning 的优化器、步数等状态；`init_from_checkpoint` 用于权重初始化/微调，两者用途不同。续训时 `max_steps` 是累计目标步数。

## 5. 加入可选目标条件

### 5.1 准备 target overlay

需要与原 Zarr episode 对齐的标注 sidecar：根目录含 `manifest.json`，每集文件位于 `episodes/<dataset>-episode-000000.npz`，包含 `target_valid`、`target_bbox_wrist`、`target_age`、`target_velocity`。长度须与 episode 一致，无目标行必须为零。

```bash
python -m egomimic.scripts.build_target_conditioned_zarr_overlay \
  --source-zarr-root "$MEMORYHPT_DATA_ROOT" \
  --sidecar-root ./data/target-sidecars \
  --output-root ./data/target-overlay

export MEMORYHPT_TARGET_DATA_ROOT=./data/target-overlay
```

Overlay 添加 `target_condition [T,10]`，原图像和状态数组使用符号链接，因此原始数据目录必须持续存在。缺失 sidecar 的 episode 会变成全 NULL 条件；应检查输出的 `target_condition_overlay_summary.json`，确认缺失数量符合预期。

### 5.2 从已有 History8 Base 微调

```bash
export MEMORYHPT_INIT_CHECKPOINT=./weights/history8-base.ckpt
export MEMORYHPT_NORM_STATS=./data/base-norm-stats

python -m egomimic.scripts.extract_norm_stats_from_checkpoint \
  --checkpoint "$MEMORYHPT_INIT_CHECKPOINT" \
  --output-dir "$MEMORYHPT_NORM_STATS"

python -m egomimic.trainHydra \
  --config-name=memoryhpt_target \
  description=memoryhpt_target_history8_base
```

该配置默认训练 30000 步，micro-batch=1、累积=4，20% episode 验证划分，训练采样目标有效帧比例为 0.5。`init_from_checkpoint_strict=false` 允许增加 target stem；复用原模型的 norm stats 可避免输入/动作尺度随微调发生变化。

以上数据、权重和统计路径必须显式设置；缺失时不会使用个人目录作为默认值。增加 target stem 时使用匹配的 Base checkpoint，不要用 Tiny checkpoint 替代。

反事实排序是另外的实验路径：`train_zarr_pingti_target_condition_history8_base_full_ranking`。它还需要 reviewed A/B manifest、`target_condition_b` 和 `target_pair_valid` 数据；普通 target 微调不要求启用它。详见 [目标条件实验说明](../docs/target_conditioned_history8_base_experiment.md)。

## 6. 可选：预计算 ResNet18 特征训练

固定视觉 backbone 时，可以先缓存每帧的 layer4 特征，训练时只执行投影、memory、trunk 和 action head。缓存应使用与初始化 checkpoint 一致的**每个相机的 backbone 权重**；已经微调过的视觉编码器不能用默认 ImageNet 权重代替。

沿用上一节的初始化 checkpoint 和 norm stats：

```bash
export MEMORYHPT_FEATURE_DATA_ROOT=./data/target-resnet18

python -m egomimic.scripts.precompute_resnet18_features_zarr \
  --input-root "$MEMORYHPT_TARGET_DATA_ROOT" \
  --output-root "$MEMORYHPT_FEATURE_DATA_ROOT" \
  --checkpoint "$MEMORYHPT_INIT_CHECKPOINT" \
  --device cuda \
  --batch-size 32 \
  --decode-workers 8 \
  --storage-dtype float16 \
  --compute-dtype bfloat16

python -m egomimic.trainHydra \
  --config-name=memoryhpt_cached \
  description=memoryhpt_target_history8_cached
```

缓存训练使用 `CachedResNet18Encoder`，raw RGB 推理仍通过它内置的冻结 ResNet 路径，无需在机器人上生成 Zarr 特征文件。预计算后不会为每次训练采样重新做图像增强；它与原始图像训练的区别不只是运行速度。缓存格式和检查方式见 [预计算说明](../docs/precomputed_resnet18_feature_training.md)。

## 7. 推理：History8 与目标条件

### 7.1 普通 History8 异步推理

设置设备和 checkpoint，使用与训练一致的两路相机方向、校准和动作表示：

```bash
export MEMORYHPT_CHECKPOINT=./weights/history8-base.ckpt
export MEMORYHPT_ROBOT_PORT=/dev/ttyUSB0
export MEMORYHPT_ROBOT_ID=my_calibrated_pingti
export MEMORYHPT_TOP_CAMERA=0
export MEMORYHPT_WRIST_CAMERA=2

python -m egomimic.robot.pingti_hpt_joint_receding_rollout_async_resnet \
  --checkpoint "$MEMORYHPT_CHECKPOINT" \
  --action-representation joint_query_delta \
  --port "$MEMORYHPT_ROBOT_PORT" \
  --robot-type pingti_lite_follower \
  --robot-id "$MEMORYHPT_ROBOT_ID" \
  --camera-type opencv \
  --top-camera "$MEMORYHPT_TOP_CAMERA" --top-camera-key front \
  --wrist-camera "$MEMORYHPT_WRIST_CAMERA" --wrist-camera-key wrist \
  --camera-width 640 --camera-height 480 --camera-fps 30 --camera-fourcc MJPG \
  --frequency 30 --query-frequency 25 --resampled-action-len 30 \
  --no-use-history-actions \
  --rollout-blend-steps 5 --rollout-blend-dims pose \
  --async-resnet-queue-size 8 --async-resnet-query-timeout-s 2.0 \
  --precision bf16 --warmup-iters 3 --max-steps 300 \
  --dry-run
```

`--dry-run` 会连接实际机器人/相机并计算策略，但不发送动作；它不是无硬件离线模式。需要实际执行时，将 `--dry-run` 替换成 `--enable-motors`。`robot-id` 必须对应现有校准，示例相机编号和设备类型需按硬件修改。

运行时每个控制 tick 编码新图像并更新历史缓存；query 时复用缓存，预测 100 步，重采样为 30 步，执行前 25 步后再规划。历史长度和 schema 从 checkpoint 读取，不应随意覆盖。同步入口是 `pingti_hpt_joint_receding_rollout.py`。

### 7.2 目标条件 checkpoint：NULL 模式与在线跟踪

使用上面的完整命令，将入口替换为：

```text
egomimic/robot/pingti_hpt_target_conditioned_receding_rollout_async_resnet.py
```

同时将 `MEMORYHPT_CHECKPOINT` 指向目标条件 checkpoint。不传 `--online-target-tracker` 或 `--target-snapshot` 时，策略使用 learned NULL token，适合与相同 checkpoint 的 target-on 行为对照。

需要在线目标条件时，在该命令中增加：

```bash
  --online-target-tracker \
  --target-yolo-model ./weights/task-detector.pt \
  --target-sam2-checkpoint ./weights/sam2.1_hiera_tiny.pt \
  --target-sam2-config configs/sam2.1/sam2.1_hiera_t.yaml \
  --target-detector-device cuda:0 --target-tracker-device cuda:0 \
  --target-detector-confidence 0.35 --target-detector-interval 5 \
  --target-sam-interval 6 --target-acquisition-hits 3 \
  --target-max-age-s 0.4 --target-release-after-s 0.50
```

以上是附加参数片段，不是独立 shell 命令。YOLO 获取候选目标、SAM2 保持目标身份、光流补偿到当前 query 帧；目标失效或过期时退回 NULL。检测器类别和权重必须与实际任务匹配。也可以通过 `--target-snapshot ./outputs/target-snapshot.json` 接入独立目标生产进程。

其他目标获取参数见 `--help`，公开推理命令见[推理指南](../docs/inference.md)。SO100 使用对应的 `so100_hpt_receding_rollout*.py`，其机器人类型和校准不能与 PingTi 混用。

### 7.3 离线比较目标条件

有标注数据但没有机器人时，可以比较同一帧的正确目标、NULL 和错误目标条件：

```bash
python -m egomimic.scripts.evaluate_optional_target_condition \
  --target-checkpoint ./weights/target-history8.ckpt \
  --base-checkpoint "$MEMORYHPT_INIT_CHECKPOINT" \
  --zarr-root "$MEMORYHPT_TARGET_DATA_ROOT" \
  --output-json ./outputs/target-evaluation.json \
  --max-valid 32 --max-invalid 32 --device cuda:0
```

该评估衡量条件对动作预测的影响，不等同于真机任务成功率。

## 8. 其他实验配置

History16、stride-2、current-only、Tiny 和反事实排序等历史配置仍保留在 `egomimic/hydra_configs/`，便于复现实验。它们不是可随意互换的别名。历史记录见[文档索引](../docs/README.md)，贡献与检查方式见[CONTRIBUTING.md](../CONTRIBUTING.md)。
