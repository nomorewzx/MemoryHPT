# MemoryHPT：源码归档、训练与推理

本目录集中保存当前代码库中 MemoryHPT 相关的**实际源码、配置、部署脚本和实验文档**，包含已经提交的历史记忆实现，以及尚未提交的目标条件、特征缓存和部署改动。

这是一个保持原始路径结构的源码快照。`source/` 中的文件与整理时工作区的对应文件逐字节一致；原来的 `egomimic/`、`deploy/` 等目录继续作为开发和运行入口。**本目录依赖 EgoVerse 基础代码，不是可以单独 `pip install` 的独立项目。** 共用文件保存完整版本，其中可能包含同文件内其他功能的修改。

## 1. 归档范围和使用方式

- 来源分支：`feature/precomputed-visual-history-experiments`。
- 来源 HEAD：`931f184a`，另包含当时工作区中的未提交修改和未跟踪文件。
- 补丁基线：`df59b94d46686cb5393785d9dce8a717a3e5a3a5`，即引入 TemporalMemory 前的提交。
- 共 225 个文件；逐文件的原路径、Git 状态、收录原因和 SHA-256 见 [manifest.json](manifest.json)。`modified` 表示相对来源 HEAD 有修改，`committed` 表示工作区与 HEAD 一致，均不代表功能验证状态。
- 不包含数据集、checkpoint、检测器/SAM2 权重、日志、视频、凭据或 Python 环境。Gamepad/DAgger 专用文件也不在本次归档范围内。

```text
MemoryHPT/
├── README.md
├── manifest.json                 # 来源、文件清单、哈希
├── SHA256SUMS                    # 源码和补丁完整性校验
├── patches/memoryhpt.patch       # 基础提交 → 本次源码快照
├── conftest.py                   # 避免仓库 pytest 重复收集归档测试
└── source/                      # 原始仓库相对路径
    ├── egomimic/
    │   ├── algo/                # HPT 集成、反事实排序损失
    │   ├── models/              # TemporalMemory、target stem、缓存编码器
    │   ├── hydra_configs/       # 训练、模型、数据、schema 及继承配置
    │   ├── rldb/                # 历史窗口、相对动作、target 数据
    │   ├── pl_utils/            # 训练包装和数据模块
    │   ├── robot/               # 同步/异步 rollout、在线目标跟踪
    │   ├── scripts/             # 预处理、离线评估、导出、benchmark
    │   └── trainHydra.py
    ├── deploy/                  # Vast/Supervisor 和 Rock5B 部署
    ├── scripts/                 # Tiny History8 训练脚本
    ├── docs/                    # 设计说明与实验记录
    └── pyproject.toml
```

在当前仓库使用时，直接在 **EgoVerse 根目录**执行下文命令，无需覆盖任何文件。不要从 `MemoryHPT/source/` 直接启动训练：它不是完整安装目录，可能造成 Python 导入和配置路径混用。

若要把快照恢复为一份可开发的完整代码树，可在当前仓库根目录创建新的 worktree，应用补丁：

```bash
MEMORYHPT_ARCHIVE="$PWD/MemoryHPT"
MEMORYHPT_WORKTREE="$(dirname "$PWD")/EgoVerse-MemoryHPT-snapshot"
git worktree add --detach "$MEMORYHPT_WORKTREE" df59b94d46686cb5393785d9dce8a717a3e5a3a5
git -C "$MEMORYHPT_WORKTREE" apply --check "$MEMORYHPT_ARCHIVE/patches/memoryhpt.patch"
git -C "$MEMORYHPT_WORKTREE" apply "$MEMORYHPT_ARCHIVE/patches/memoryhpt.patch"
cd "$MEMORYHPT_WORKTREE"
```

该操作恢复源码，不会恢复外部依赖、数据或权重。补丁适用于指定基线，不应再次应用到已经包含这些改动的当前分支。新建 worktree 后，需要按其项目环境安装说明安装依赖；使用 editable install 时要注意它指向的代码目录。

校验归档完整性：

```bash
(cd MemoryHPT && sha256sum -c SHA256SUMS)
```

本目录是静态快照；后续修改原目录不会自动同步到这里。`pyproject.toml` 排除了 `MemoryHPT` 命名空间，避免安装时把归档副本作为另一套 Python 包收集。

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
| 历史压缩 | [temporal_memory.py](source/egomimic/models/temporal_memory.py) |
| HPT 集成及反事实损失 | [hpt.py](source/egomimic/algo/hpt.py) |
| 可选目标 token | [models/target_condition.py](source/egomimic/models/target_condition.py) |
| 数据适配与目标采样 | [rldb/zarr/target_condition.py](source/egomimic/rldb/zarr/target_condition.py) |
| 缓存特征/原始图像双路径 | [precomputed_visual_features.py](source/egomimic/models/precomputed_visual_features.py) |
| 在线目标获取与跟踪 | [online_apricot_target_tracker.py](source/egomimic/robot/online_apricot_target_tracker.py) |

## 3. 环境和数据

以下命令均从 EgoVerse 根目录运行，示例中的 `/absolute/path/...` 需要替换为实际路径。沿用主仓库的安装方式和依赖版本；新环境参见主仓库 `README.md`、`requirements.txt` 和 `pyproject.toml`。

先激活项目环境：

```bash
source emimic/bin/activate
```

本机实际使用的是 Conda 的 `emimic`，不存在上面的 venv 激活文件时，使用：

```bash
source /home/zxwang/miniconda3/bin/activate emimic
```

如果在 Slurm 集群上训练或测试训练，先申请 GPU；sky1/sky2 使用仓库约定：

```bash
salloc -p rl2-lab -A rl2-lab --gres=gpu:a40:1 -c 12 --mem=30G
```

训练使用 episode 级 Zarr 数据，resolver 需要双相机、关节位置、关节负载、动作和 episode 元数据。数据字段映射由 `So100SingleArm.get_keymap(mode="joint_load_dual_camera")` 完成；不要直接把 LeRobot 原始目录当成 Zarr 根目录。已有数据转换与下载步骤见 [云训练说明](source/docs/vast_training_operations.md) 和 [数据传输说明](source/docs/oss_zarr_episode_transfer.md)。

推理还需要支持对应 PingTi/SO100 硬件的 LeRobot 环境、相机和校准文件。在线目标跟踪另需可用的 YOLO/Ultralytics、SAM2 及对应权重，不能仅凭训练依赖判断硬件推理环境已齐备。

## 4. 训练 History8 Base

```bash
export PINGTI_HPT_JOINT_LOAD_ZARR_ROOT=/absolute/path/to/joint-load-dual-camera-zarr

python egomimic/trainHydra.py \
  --config-name=train_zarr_pingti_right_arm_joint_load_dual_camera_history8_camera_only_relative_joint_equal_swing_epochs \
  description=memoryhpt_history8_base \
  trainer.max_steps=60000 \
  model.scheduler.T_max=60000 \
  data.train_dataloader_params.so100_singlearm.batch_size=4 \
  trainer.accumulate_grad_batches=8
```

该示例从头训练，有效 batch 为单卡 `4 × 8 = 32`。原配置的 `138694` 步用于特定实验的等 epoch 对照；示例显式改为 60000 步，同时修改 scheduler 周期。调整 micro-batch 时应同时考虑梯度累积。

该配置为 **train-only**，使用全部 episodes，关闭 validation。需要保留独立验证集时，应修改数据 split 和 trainer validation 设置，而不是只打开 `limit_val_batches`。

输出通常位于：

```text
logs/pingti_hpt/memoryhpt_history8_base/
├── .hydra/                  # 实际运行配置
├── checkpoints/             # step_*.ckpt、last.ckpt
├── csv/                     # 指标
└── norm_stats/              # 归一化统计
```

实际路径以 `hydra.run.dir` 和运行输出为准。归一化统计也保存在 checkpoint 的 data schematic state 中。

断点续训使用同一模型/数据配置，并传入完整训练状态：

```bash
python egomimic/trainHydra.py \
  --config-name=train_zarr_pingti_right_arm_joint_load_dual_camera_history8_camera_only_relative_joint_equal_swing_epochs \
  description=memoryhpt_history8_base_resume \
  ckpt_path=/absolute/path/to/last.ckpt \
  trainer.max_steps=60000 \
  model.scheduler.T_max=60000 \
  data.train_dataloader_params.so100_singlearm.batch_size=4 \
  trainer.accumulate_grad_batches=8
```

`ckpt_path` 恢复 Lightning 的优化器、步数等状态；`init_from_checkpoint` 用于权重初始化/微调，两者用途不同。续训时 `max_steps` 是累计目标步数。

## 5. 加入可选目标条件

### 5.1 准备 target overlay

需要与原 Zarr episode 对齐的标注 sidecar：根目录含 `manifest.json`，每集文件位于 `episodes/<dataset>-episode-000000.npz`，包含 `target_valid`、`target_bbox_wrist`、`target_age`、`target_velocity`。长度须与 episode 一致，无目标行必须为零。

```bash
python egomimic/scripts/build_target_conditioned_zarr_overlay.py \
  --source-zarr-root "$PINGTI_HPT_JOINT_LOAD_ZARR_ROOT" \
  --sidecar-root /absolute/path/to/exported-target-sidecars \
  --output-root /absolute/path/to/target-condition-overlay

export PINGTI_TARGET_CONDITION_ZARR_ROOT=/absolute/path/to/target-condition-overlay
```

Overlay 添加 `target_condition [T,10]`，原图像和状态数组使用符号链接，因此原始数据目录必须持续存在。缺失 sidecar 的 episode 会变成全 NULL 条件；应检查输出的 `target_condition_overlay_summary.json`，确认缺失数量符合预期。

### 5.2 从已有 History8 Base 微调

```bash
export HPT_HISTORY8_BASE_INIT_CKPT=/absolute/path/to/history8-base.ckpt
export HPT_TARGET_NORM_STATS=/absolute/path/to/base-norm-stats

python egomimic/scripts/extract_norm_stats_from_checkpoint.py \
  --checkpoint "$HPT_HISTORY8_BASE_INIT_CKPT" \
  --output-dir "$HPT_TARGET_NORM_STATS"

python egomimic/trainHydra.py \
  --config-name=train_zarr_pingti_target_condition_history8_base \
  description=memoryhpt_target_history8_base
```

该配置默认训练 30000 步，micro-batch=1、累积=4，20% episode 验证划分，训练采样目标有效帧比例为 0.5。`init_from_checkpoint_strict=false` 允许增加 target stem；复用原模型的 norm stats 可避免输入/动作尺度随微调发生变化。

该环境变量的默认值在旧实验配置中可能是作者机器上的绝对路径，因此务必显式设置以上三个数据/权重/统计路径。增加 target stem 时使用匹配的 Base checkpoint，不要用 Tiny checkpoint 替代。

反事实排序是另外的实验路径：`train_zarr_pingti_target_condition_history8_base_full_ranking`。它还需要 reviewed A/B manifest、`target_condition_b` 和 `target_pair_valid` 数据；普通 target 微调不要求启用它。详见 [目标条件实验说明](source/docs/target_conditioned_history8_base_experiment.md)。

## 6. 可选：预计算 ResNet18 特征训练

固定视觉 backbone 时，可以先缓存每帧的 layer4 特征，训练时只执行投影、memory、trunk 和 action head。缓存应使用与初始化 checkpoint 一致的**每个相机的 backbone 权重**；已经微调过的视觉编码器不能用默认 ImageNet 权重代替。

沿用上一节的初始化 checkpoint 和 norm stats：

```bash
export PINGTI_TARGET_CONDITION_RESNET18_FEATURE_ZARR_ROOT=/absolute/path/to/target-resnet18-cache

python egomimic/scripts/precompute_resnet18_features_zarr.py \
  --input-root "$PINGTI_TARGET_CONDITION_ZARR_ROOT" \
  --output-root "$PINGTI_TARGET_CONDITION_RESNET18_FEATURE_ZARR_ROOT" \
  --checkpoint "$HPT_HISTORY8_BASE_INIT_CKPT" \
  --device cuda \
  --batch-size 32 \
  --decode-workers 8 \
  --storage-dtype float16 \
  --compute-dtype bfloat16

python egomimic/trainHydra.py \
  --config-name=train_zarr_pingti_target_condition_history8_cached_resnet18 \
  description=memoryhpt_target_history8_cached
```

缓存训练使用 `CachedResNet18Encoder`，raw RGB 推理仍通过它内置的冻结 ResNet 路径，无需在机器人上生成 Zarr 特征文件。预计算后不会为每次训练采样重新做图像增强；它与原始图像训练的区别不只是运行速度。缓存格式和检查方式见 [预计算说明](source/docs/precomputed_resnet18_feature_training.md)。

## 7. 推理：History8 与目标条件

### 7.1 普通 History8 异步推理

设置设备和 checkpoint，使用与训练一致的两路相机方向、校准和动作表示：

```bash
export MEMORYHPT_CKPT=/absolute/path/to/history8-base.ckpt
export MEMORYHPT_PORT=/dev/ttyUSB0
export MEMORYHPT_ROBOT_ID=bimanual_pingti_follower_right
export MEMORYHPT_TOP_CAMERA=4
export MEMORYHPT_WRIST_CAMERA=6

python egomimic/robot/pingti_hpt_joint_receding_rollout_async_resnet.py \
  --checkpoint "$MEMORYHPT_CKPT" \
  --action-representation joint_query_delta \
  --port "$MEMORYHPT_PORT" \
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

同时将 `MEMORYHPT_CKPT` 指向目标条件 checkpoint。不传 `--online-target-tracker` 或 `--target-snapshot` 时，策略使用 learned NULL token，适合与相同 checkpoint 的 target-on 行为对照。

需要在线目标条件时，在该命令中增加：

```bash
  --online-target-tracker \
  --target-yolo-model /absolute/path/to/task-detector.pt \
  --target-sam2-checkpoint /absolute/path/to/sam2.1_hiera_tiny.pt \
  --target-sam2-config configs/sam2.1/sam2.1_hiera_t.yaml \
  --target-detector-device cuda:0 --target-tracker-device cuda:0 \
  --target-detector-confidence 0.35 --target-detector-interval 5 \
  --target-sam-interval 6 --target-acquisition-hits 3 \
  --target-max-age-s 0.4 --target-release-after-s 0.50
```

以上是附加参数片段，不是独立 shell 命令。YOLO 获取候选目标、SAM2 保持目标身份、光流补偿到当前 query 帧；目标失效或过期时退回 NULL。检测器类别和权重必须与实际任务匹配。也可以通过 `--target-snapshot /absolute/path/to/snapshot.json` 接入独立目标生产进程。

完整的目标获取参数、视频和 JSONL 日志示例见 [部署命令](source/docs/forward_deployment_cmd.md)；其中历史实验的绝对路径须替换。SO100 使用对应的 `so100_hpt_receding_rollout*.py`，其机器人类型和校准不能与 PingTi 混用。

### 7.3 离线比较目标条件

有标注数据但没有机器人时，可以比较同一帧的正确目标、NULL 和错误目标条件：

```bash
python egomimic/scripts/evaluate_optional_target_condition.py \
  --target-checkpoint /absolute/path/to/target-history8.ckpt \
  --base-checkpoint "$HPT_HISTORY8_BASE_INIT_CKPT" \
  --zarr-root "$PINGTI_TARGET_CONDITION_ZARR_ROOT" \
  --output-json /absolute/path/to/target-evaluation.json \
  --max-valid 32 --max-invalid 32 --device cuda:0
```

该评估衡量条件对动作预测的影响，不等同于真机任务成功率。

## 8. 配置变体与验证范围

归档同时保留 History16、stride-2、current-only、Tiny、relative-joint、cached ResNet18 和 Jujube 数据实验配置。它们属于不同对照或部署路径，不能仅凭文件名相近就互换 checkpoint、归一化统计或数据 schema。Rock5B/RKNN 的导出和部署脚本在 `source/egomimic/scripts/` 与 `source/deploy/rock5b/`。

本次整理验证了归档哈希、补丁从基线恢复后与源码快照一致，以及 Hydra 配置组合和文档链接；没有启动训练，也没有连接机器人执行推理。现有实验结果见 [实验日志](source/docs/memoryhpt_apricot_experiment_log.md)，架构细节见 [历史记忆说明](source/docs/hpt_temporal_history.md)。
