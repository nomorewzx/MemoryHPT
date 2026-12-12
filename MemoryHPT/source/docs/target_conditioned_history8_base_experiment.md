# Optional Target-Conditioned History8 HPT Base：实验方案与小规模结论

更新日期：2026-09-20

> **结果更正（2026-09-20）：** 第一版 300-step checkpoint 的 HPT 通用输入路径曾在
> `target_condition` 进入 target stem 前错误加入正弦位置编码，导致 `cx`、`w`
> 被 clamp 为 1，并偏移 `age`、`vy`、`vh`。该问题现已修复为 target stem 显式
> 跳过 pre-stem positional embedding，并已重跑同一 13-episode / 300-step 对照
> 实验。第一版第 4.2 节的 NULL/valid-path 结论仍可保留；修复后结果与严格同帧
> 对比见第 4.4 节。

## 1. 目标与边界

目标模型是现有 **History8 HPT Base**，不是 HPT Tiny：

| 项目 | 固定值 |
|---|---:|
| HPT embedding dim | 256 |
| Transformer blocks | 16 |
| History horizon | 8 |
| History modalities | top camera + wrist camera |
| Action | `actions_joint_query_delta`, 100-step training chunk |

Target condition 是当前 wrist frame 上的：

```text
[valid, cx, cy, w, h, age_s, vx, vy, vw, vh]
```

它是 current-only token，不进入 8-frame temporal memory。`valid=0` 时不是让网络
自行猜测，而是由 `OptionalTargetConditionStem` 显式切换到 learned NULL token；
训练时对有效 target 使用 25% condition dropout，使 target-off 路径持续得到训练。

本阶段只回答两个问题：

1. target 不存在时，策略是否仍能作为 History8 policy 工作；
2. target 存在时，策略是否真正使用 bbox 区分目标实例。

本报告是离线小规模结论，不把 action MSE 等同于真机采摘成功率。

## 2. 数据链路

```mermaid
flowchart LR
    A["LeRobot Apricot episodes"] --> B["EgoVerse joint/load dual-camera Zarr"]
    C["2,383 accepted wrist target tracks"] --> D["Dense per-episode sidecar"]
    B --> E["Lightweight Zarr overlay"]
    D --> E
    E --> F["History8 HPT Base fine-tune"]
    F --> G["correct / off / wrong bbox counterfactual eval"]
    F --> H["new target-conditioned rollout"]
    I["YOLO + SAM2 Tiny + optical flow sidecar"] --> H
```

### 2.1 标注输入审计

使用的导出：

```text
/home/zxwang/repos/pick-target-annotator/workspace/
  apricot_wrist_target_only_all_single_arm/exports/
  apricot-all-single-arm-target-only-current-2383
```

审计结果：

| 项目 | 结果 |
|---|---:|
| 数据集日期 | 13 |
| 原始 episodes | 414 |
| accepted jobs | 2,383 |
| skipped jobs | 113 |
| 未决、未进入训练的 jobs | 4 |
| dense frames | 590,943 |
| accepted mock tracks | 0 |
| exporter validate | PASS |

4 条曾错误引用 mock artifact 的 accepted revision 已重新运行真实 SAM2 Tiny 并重新
接受。24 条 track 在 commitment 后最初 1--16 帧尚无真实 bbox；这些帧保持
`target_valid=0`，没有用未来 bbox 反向填充。

### 2.2 小数据集

为了快速验证 plumbing 和建模假设，从每个日期取 episode 0，共 13 episodes：

| 项目 | 数量 |
|---|---:|
| 总帧数 | 20,269 |
| target-valid frames | 7,799（38.48%） |
| train frames | 17,492 |
| validation frames | 2,777 |
| 训练采样 | target-on / target-off = 50% / 50% |

文件：

```text
data/pingti_target_condition_small_source
data/pingti_target_condition_small_overlay
```

Overlay 只新增 `target_condition [T,10]`，图像、joint、load、action 数组链接回源
Zarr，避免复制整套视频数据。

## 3. 已执行的小规模实验

### 3.1 训练设置

| 项目 | 值 |
|---|---|
| 初始化 | 原 History8 HPT Base `step_42000.ckpt` |
| 新参数 | optional target stem + NULL token |
| Optimizer LR | 2e-5 |
| Steps | 300 optimizer steps / 600 mini-batches |
| Batch | 1，gradient accumulation 2 |
| Camera encoder | frozen ResNet18 |
| Precision | bf16 |
| GPU | RTX 5080 Laptop |
| Python / Torch | `lerobot_py312`, Torch 2.10.0+cu128 |
| Normalization | 精确复用原 Base checkpoint 的 norm stats |

Checkpoint：

```text
logs/pingti_hpt/
  hpt_fm_pingti_target_condition_base_history8_offline_small_13ep_300/
  checkpoints/step_300.ckpt
```

训练路径先通过 2-step forward/backward/validation smoke test。300-step 运行中，首次
validation flow-matching loss 为 0.01555，step 100 为 0.00769，step 300 为
0.00770。训练本身稳定，但普通 validation loss 不能证明 policy 使用了 bbox。

### 3.2 反事实离线评估

从 episode-disjoint validation split 分层抽取：

- 128 个 target-valid frame；
- 128 个 target-invalid frame；
- 每个 frame 比较前 30 个 action steps；
- 同一帧的不同 intervention 使用相同 flow-matching 随机 seed；
- `wrong target` 保留有效 flag 和 bbox 尺寸，把 bbox center 平移半个画面。

Target-valid frame 比较：

1. `correct`：人工审核的 SAM2 bbox；
2. `off`：全零 target condition；
3. `wrong`：错误但形式有效的 bbox。

Target-invalid frame 比较：

1. 新模型的 target-off 模式；
2. 原始 History8 HPT Base。

完整结果：

```text
logs/pingti_hpt/
  hpt_fm_pingti_target_condition_base_history8_offline_small_13ep_300/
  offline_eval_128x128.json
```

## 4. 小规模实验结论

### 4.1 Optional/no-target 路径：初步通过

| Target-invalid frames | Mean action MSE |
|---|---:|
| 新模型，target off | 3.21916 |
| 原始 History8 Base | 3.51811 |

新模型没有表现出 no-target 退化：paired mean improvement 为 0.29895，即相对
8.50%；95% CI 为 `[0.02429, 0.57360]`。这不能证明真机性能提高，但可以排除
“一加入 optional token，target-off 路径立即失效”这一失败模式。

### 4.2 valid flag 被模型使用：是

在 target-valid frames 上，把 condition 从 correct 切为 off，预测 action 的平均
绝对变化为 0.02007。说明 NULL token / valid gating 已进入策略计算图，并非完全被
忽略。

### 4.3 bbox 实例选择能力：当前小实验没有证明

| Target-valid intervention | Mean action MSE |
|---|---:|
| correct bbox | 1.943776 |
| target off | 1.945385 |
| wrong bbox | 1.943935 |

配对结果：

| 对比 | Mean advantage | Relative | 95% CI | Win rate |
|---|---:|---:|---:|---:|
| correct vs off | 0.001608 | 0.0827% | `[-0.00673, 0.00995]` | 57.03% |
| correct vs wrong | 0.000159 | 0.0082% | `[-0.00135, 0.00167]` | 53.91% |

两个置信区间都跨 0。虽然 correct 与 wrong bbox 产生非零 action difference
（MAE 0.00425），但它远小于 correct 与 off 的差异（0.02007）。当前模型主要学到
“有没有 target”，还没有可靠学到“是哪个 target”。因此这份 300-step checkpoint
只适合验证代码链路，**不应作为 target commitment 已解决的真机结论**。

最可能原因是：13 个 episode / 600 mini-batches 太小；多果歧义样本占比未知；原始
视觉 policy 已能仅凭图像预测示范动作，存在忽略 bbox 的捷径；25% condition
dropout 进一步减少了早期 bbox supervision。

### 4.4 修复 positional encoding 后的严格同帧重跑

修复后的运行保持模型、13 episodes、初始化 checkpoint、训练 seed、300 optimizer
steps、采样策略及 normalization statistics 不变。RTX 5080 Laptop 上训练墙钟时间约
1 分 51 秒。checkpoint：

```text
logs/pingti_hpt/
  hpt_fm_pingti_target_condition_base_history8_offline_small_13ep_300_posencfix/
  checkpoints/step_300.ckpt
```

反事实评估使用与第一版完全相同的 128 target-valid、128 target-invalid frames 和
seed `20260920`：

```text
logs/pingti_hpt/
  hpt_fm_pingti_target_condition_base_history8_offline_small_13ep_300_posencfix/
  offline_eval_128x128_seed20260920.json
```

| Metric | 第一版（输入受污染） | 修复后 | 解释 |
|---|---:|---:|---|
| correct/off action MAE | 0.02007 | 0.02198 | target-on/off 响应接近 |
| correct/wrong action MAE | 0.00425 | 0.00675 | bbox identity 响应增加 58.6% |
| correct vs wrong paired advantage | +0.000159 | -0.000465 | 修复后仍无正确性优势 |
| correct vs wrong win rate | 53.91% | 51.56% | 接近随机 |
| target-off MSE | 3.21916 | 3.21883 | optional/no-target 路径基本不变 |

修复后的 `correct vs wrong` 95% CI 为 `[-0.00295, 0.00202]`，仍跨 0。结论是：

1. 修复确实恢复了 `cx/w` 信号；错误 bbox 对动作的扰动明显增大；
2. 300-step 小训练没有把更强的 bbox sensitivity 转化为“正确 bbox 更接近示范动作”；
3. 该规模适合验证 plumbing，但不足以证明实例选择能力，这与实验前预期一致；
4. 旧 checkpoint 不应继续使用，后续实验以 `posencfix` checkpoint/代码路径为起点。

## 5. 完整实验计划

### Stage A：全量数据与切分

1. 将 414 episodes 全量转换并挂接 `current-2383` sidecar。
2. 保持 episode-level split；另做 date-held-out split，至少将两个完整采集日期只放
   validation，防止同一天背景泄漏。
3. 单独建立 multi-fruit hard subset：wrist view 同时出现至少两个 Apricot，且目标
   间中心距离小于设定阈值。这是 target commitment 的核心测试集。
4. 报告 target-on 时长、bbox size、速度、遮挡 gap、每画面候选数分布。

在全量训练前增加一个 **中等规模趋势实验**，使用固定且可复现的嵌套切分：

| split | 选择 | episodes | 用途 |
|---|---|---:|---|
| train13 | 每个采集日期 episode 0 | 13 | 1k-step 低成本趋势基线 |
| train52 | 每个采集日期 episodes 0--3 | 52 | 3k-step 中等规模实验；包含 train13 |
| valid26 | 每个采集日期 episodes 4--5 | 26 | 两个训练规模共用、与训练完全 episode-disjoint |

该切分不再依赖 `valid_ratio=0.2` 对当前 root 临时随机拆分，因此 13/52 模型在完全相同
的 validation episodes 上比较。

### Stage B：训练消融

所有实验均从同一个 History8 HPT Base checkpoint 初始化，禁止 Tiny HPT：

| ID | 条件 | 目的 |
|---|---|---|
| B0 | 原 History8 Base，不加 target | baseline |
| B1 | optional target，dropout 25% | 当前设计 |
| B2 | optional target，dropout 10% | 检查 bbox 信号是否被过度 dropout |
| B3 | B1 + target-valid hard-sample oversampling | 强化多果 commitment |
| B4 | B3 + real-alternative-target ranking loss | 用同帧另一颗真实 Apricot B 明确惩罚忽略实例 |

先跑 1k / 3k steps checkpoint sweep，再决定是否进行完整 30k fine-tune。每个候选至少
3 个 seed；checkpoint 选择依据必须包含 counterfactual metric，不能只看 BC loss。

### Stage C：离线判定门槛

进入真机前建议同时满足：

1. target-off 相对 B0 的 action MSE 退化不超过 5%；
2. demonstrated target A 对同帧真实另一颗 Apricot B 在 multi-fruit subset 上的 paired improvement > 2%，
   95% CI 下界 > 0；
3. A 胜过 B 的 clip 比例 > 65%；
4. correct/off 切换时的 action jump 无异常尖峰；
5. 注入 50/100/200 ms bbox delay 后，光流外推版本优于直接使用 stale bbox；
6. `valid=false`、stale snapshot、identity mismatch 均输出精确零 condition。

这里的 A→B counterfactual 不再采用把 bbox 平移半幅画面的 synthetic `wrong bbox`。
B 来自原 YOLO-world prelabel 在同一帧保留的另一颗果，必须满足：与 A 低 IoU、中心有
足够间隔、至少 0.5 s 多帧关联稳定，并通过 contact-sheet 视觉审计。

非真机条件下不能直接观察 B intervention 后的真实图像运动，因此方向指标使用一个有
独立 validity gate 的代理：先用 train split 的真实示范动作和 SO101 URDF，学习
“gripper-frame FK motion → demonstrated target image direction”的简单 ridge probe；
再在 valid split 的真实示范动作上报告 held-out R²、cosine 和 x/y sign accuracy。只有
该 probe 在 held-out 上可靠时，才解释 policy A→B 的 decoded direction；否则只报告
A/B action sensitivity 与 demonstrated-action MSE，不声称“朝 B 运动”。

300-step 小实验只满足第 1 条。随后完成的 13ep/1k、52ep/1k--3k 中等规模实验表明：
52ep/2k 和 52ep/3k 的 optional target-off 路径相对原 Base 没有显著退化，但 A/B 实例选择
仍不满足第 2、3 条。完整数值和结论见
`docs/target_conditioned_history8_base_medium_results.md`。

### Stage D：在线 tracker 独立验证

YOLO 只负责 event trigger / seed proposal；SAM2 Tiny 负责 committed identity；两次
SAM2 更新之间用光流 warp 到最新帧。在线模块必须独立报告：

- detector、SAM2、光流和端到端 latency p50/p95；
- bbox IoU / center error；
- ID switch、lost、reacquire rate；
- snapshot age；
- multi-fruit hard clips 的 commitment accuracy。

Tracker 通过 atomic rename 发布 JSON；policy rollout 不直接依赖 tracker 的 Python
环境。

当前实现采用严格 causal 的四状态机：`NO_TARGET -> ACQUIRE_PENDING -> COMMITTED ->
LOST_GRACE`。YOLO proposal 必须连续稳定命中且与第二候选保有 margin 才能 commit；一旦
commit，运行中不允许切换到另一颗杏子。SAM2 Tiny 以默认每 6 帧（30 FPS 下约 5 Hz）
维护权威的实例 anchor；LK 光流只把最近的 YOLO/SAM anchor 短时投影到当前 wrist frame，
光流结果不会写回 SAM2 memory，也不会替换权威 anchor。延迟返回的 SAM mask 从它的 source
frame 经缓存的相邻帧 warp 到当前帧，然后重新建立短时光流 anchor。anchor 超过 300 ms、
光流面积超过 anchor 的 2.5 倍、单轴尺度超过 1.8 倍或 bbox 超过画面 30% 时 fail closed
为 target-off。夹爪从开到闭的边沿会清除 commitment，让下一次采摘重新选目标。

producer 与 HPT 位于独立进程，并在进入机器人控制循环前完成模型加载和 warm-up。两者
共享 RTX 5080 Laptop GPU，但 detector/SAM 只允许在一次 HPT query 之后的预留 frame
phase 发起；HPT 使用高优先级 CUDA stream。这样既避免 CPU SAM2 的低吞吐，也避免同进程
并发导致的 query 抖动。bbox snapshot 通过原子 JSON 发布，队列满时丢旧帧而不阻塞机械臂
控制线程。

5080 Laptop、History8 HPT Base control-42k、360 帧真实 wrist-video 联跑结果：

| 模块 | p50 | p95 |
|---|---:|---:|
| HPT-only query 基线 | 27.7 ms | 29.9 ms |
| HPT query + 在线 producer | 27.4 ms | 31.9 ms |
| HPT query + producer + CPU overlay/MP4 | 28.6 ms | 33.6 ms |
| YOLO-World | 6.6 ms | 9.3 ms |
| SAM2 Tiny 512 | 9.0 ms | 31.6 ms |
| LK 光流 | 2.8 ms | 4.0 ms |

该次联跑 tracker 处理 360/360 帧、0 丢帧。这里验证的是真实录制视频上的 causal pipeline
和本机时延。加入 overlay 的独立复测同样写出 360/360 帧、0 丢帧、0 编码错误；尚不
等价于机械臂闭环成功率验证。

实际部署继续使用原 History8 实验的 async-ResNet 路径。按既有参数
`frequency=30 / query-frequency=25` 重新联跑 600 帧：

| async-ResNet 配置 | HPT query p50 | HPT query p95 |
|---|---:|---:|
| HPT-only | 40.6 ms | 43.8 ms |
| HPT + producer + CPU overlay/MP4 | 37.1 ms | 42.7 ms |

完整组合中 async ResNet、tracker 和 overlay 都处理 600/600 帧、0 丢帧。真机应使用
带 `_async_resnet.py` 后缀的新入口。

## 6. 新 rollout 脚本

新入口：

```text
egomimic/robot/pingti_hpt_target_conditioned_receding_rollout.py
egomimic/robot/pingti_hpt_target_conditioned_receding_rollout_async_resnet.py
```

原有 `pingti_hpt_joint_receding_rollout.py` 未修改。新脚本复用其机器人安全、相机、
receding-horizon 和日志逻辑，并增加：

- 强制 checkpoint 是 History8 HPT Base（256 / 16 / H8）；
- 强制 checkpoint 含 `target_condition`；
- 默认 `joint_query_delta` action representation；
- 同一 `track_id` commitment；
- snapshot age 限制和 stale release；
- ID switch、非法 bbox、过期或解析失败时 fail closed 为全零 condition；
- 不提供 `--target-snapshot` 时自动进入 target-off 模式；
- 默认仍是 dry-run，只有显式 `--enable-motors` 才发动作。

Tracker snapshot schema：

```json
{
  "camera_timestamp_ns": 100000000000,
  "target_valid": true,
  "target_instance_id": "apricot-7",
  "bbox_cxcywh": [0.50, 0.40, 0.20, 0.25],
  "velocity_cxcywh_per_s": [0.10, -0.20, 0.00, 0.00],
  "source": "sam2_flow",
  "tracker_state": "COMMITTED",
  "reset": false,
  "detector_candidates": [
    {
      "candidate_id": "yolo-2",
      "bbox_cxcywh": [0.50, 0.40, 0.20, 0.25],
      "score": 0.87,
      "selected": true
    }
  ],
  "sam2_mask_contours": [[[0.42, 0.31], [0.58, 0.31], [0.58, 0.49]]],
  "latency_ms": {"detector": 7.0, "sam2": 31.0, "flow": 1.5}
}
```

`bbox_cxcywh`、velocity 和 mask contour 均使用归一化 wrist-image 坐标。
`detector_candidates`、`sam2_mask_contours` 和 `latency_ms` 只用于诊断可视化，不进入
HPT condition。rollout 仍兼容早期的 `capture_timestamp_s / valid / bbox /
velocity / track_id` 字段。

Dry-run 示例：

```bash
source /home/zxwang/miniconda3/etc/profile.d/conda.sh
conda activate lerobot_py312

python egomimic/robot/pingti_hpt_target_conditioned_receding_rollout.py \
  --checkpoint outputs/target_condition_history8_332ep_v1/control/step_42000.ckpt \
  --online-target-tracker \
  --target-max-age-s 0.20 \
  --target-release-after-s 0.50 \
  --record-video \
  --wrist-video-path logs/pingti_hpt/rollout_videos/control_42k_wrist.mp4 \
  --target-viz-video-path logs/pingti_hpt/rollout_videos/control_42k_wrist_target_overlay.mp4 \
  --target-viz-jsonl logs/pingti_hpt/rollout_videos/control_42k_tracker.jsonl \
  --dry-run
```

PingTi 实机上已确认 top camera index 为 `0`、wrist camera index 为 `2`；不要沿用旧命令
中反过来的 `--camera 2 --wrist-camera 0`。

沿用既有 History8 relative-joint 参数的真机命令：

```bash
python egomimic/robot/pingti_hpt_target_conditioned_receding_rollout_async_resnet.py \
  --checkpoint "$CKPT" \
  --action-representation joint_query_delta \
  --port /dev/ttyUSB0 \
  --robot-id bimanual_pingti_follower_right \
  --camera-type opencv \
  --camera 0 \
  --camera-key front \
  --wrist-camera 2 \
  --wrist-camera-key wrist \
  --camera-width 640 --camera-height 480 --camera-fps 30 --camera-fourcc MJPG \
  --frequency 30 --query-frequency 25 \
  --resampled-action-len 30 \
  --rollout-blend-steps 5 --rollout-blend-dims pose \
  --action-start-index 0 --no-use-history-actions \
  --async-resnet-queue-size 8 --async-resnet-query-timeout-s 2.0 \
  --warmup-iters 3 --max-steps 2700 \
  --max-joint-delta-deg 10.0 --joint-limit-margin-deg 1.5 \
  --max-gripper-delta 30.0 --lerobot-max-relative-target 20.0 \
  --stuck-action warn --stuck-window 30 \
  --post-rollout-hold-s 1.0 --print-every 30 \
  --precision bf16 --keep-torque-on-disconnect \
  --online-target-tracker \
  --record-video \
  --enable-motors
```

第一次现场检查时把最后的 `--enable-motors` 换成 `--dry-run`。默认生成原始 top/wrist
视频；wrist target overlay 与逐帧 tracker JSONL 会在 wrist 视频旁自动生成。实时窗口默认
关闭，需要现场查看时再显式加入 `--target-viz-window`。

为了避免读取半写 JSON，producer 必须先写临时文件，再用原子 rename 覆盖 snapshot。
overlay 是原始 wrist frame 的副本；HPT 始终读取未绘制的原图。绘制、JSONL 写入和
视频编码全部在 CPU 后台线程执行，主循环只做 non-blocking enqueue；队列满则丢可视化
帧，不等待编码。图中显示 detector
候选、selected candidate、SAM2 mask、committed bbox、snapshot age、tracker state、
模块 latency，以及该帧 HPT 最终是否接受 condition（含拒绝原因）。

`--target-viz-window` 可用于现场实时查看，但默认关闭；推荐以 overlay MP4 + JSONL 作为
正式 rollout 的审计产物，避免 GUI 对桌面和控制进程造成不必要的干扰。不开启
`--online-target-tracker` 且不提供 `--target-snapshot` 时，模型仍按训练设计进入全零
target-off 模式。

## 7. 复现实验命令

训练：

```bash
PINGTI_TARGET_CONDITION_ZARR_ROOT=$PWD/data/pingti_target_condition_small_overlay \
python egomimic/trainHydra.py \
  --config-name train_zarr_pingti_target_condition_history8_base_offline_small \
  description=hpt_fm_pingti_target_condition_base_history8_offline_small_13ep_300 \
  norm_stats.precomputed_norm_path=$PWD/data/pingti_target_condition_base_norm
```

离线反事实评估：

```bash
python egomimic/scripts/evaluate_optional_target_condition.py \
  --target-checkpoint logs/pingti_hpt/hpt_fm_pingti_target_condition_base_history8_offline_small_13ep_300/checkpoints/step_300.ckpt \
  --base-checkpoint logs/pingti_hpt/hpt_fm_pingti_multi_apricot_dual_camera_base_history8_camera_only_relative_joint_scratch_equal_swing_epochs_mb16x2_ckpt6k/checkpoints/step_42000.ckpt \
  --zarr-root data/pingti_target_condition_small_overlay \
  --output-json logs/pingti_hpt/hpt_fm_pingti_target_condition_base_history8_offline_small_13ep_300/offline_eval_128x128.json \
  --max-valid 128 --max-invalid 128 --num-workers 2
```
