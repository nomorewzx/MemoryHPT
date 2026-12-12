# Optional Target-Conditioned History8 HPT Base：方案、实现与真机实验总结

更新日期：2026-09-25

## 1. 摘要

本项目希望解决多果密集场景中的 **target commitment** 问题：机械臂仍由模仿学习策略完成无目标的全局接近，但一旦 wrist camera 中出现可稳定辨认的 Apricot，外部感知模块选择并持续跟踪同一个实例，HPT 在后续动作中接收该实例的 target condition。

最终系统由两部分组成：

1. **Optional Target-Conditioned History8 HPT Base**：在原 History8 HPT Base 上增加 current-only target token；没有目标时使用 learned NULL token，策略仍可独立接近和采摘。
2. **在线 causal target producer**：场景专用 YOLO 建立候选，SAM2 Tiny 维护实例身份，轻量 LK optical flow 将最近的权威测量投影到最新 wrist frame。感知运行在独立进程中，并安排在 HPT query 之后的 GPU 空档执行。

最终真机使用的是全量训练的 control 模型 `step_42000.ckpt`，不是 HPT Tiny。两轮可比实验合并后：

| 条件 | 成功计数 | Success Rate |
|---|---:|---:|
| Target Conditioned，无 gripper mask | 74.5 / 118 | **63.14%** |
| Target Off | 58 / 118 | **49.15%** |
| 绝对差异 | — | **+13.98 percentage points** |

这里按逐行 rollout score 加总。原始人工记录另写了 `32.5/48`，但第一轮无 mask 的10行实际相加为 `33/48`；若以后确认应扣除哪一行的0.5分，合并值将变回 `74/118 = 62.71%`。这个差异不改变下文的方向性显著结论。

以 rollout 为独立样本、按实验批次分层的精确置换检验得到：

- campaign-adjusted rollout-level effect：**+13.93 pp**（按逐行值）；
- 预先指定方向假设 `Target Conditioned > Target Off`：**单侧 p = 0.0254**；
- 双侧检验：`p = 0.0508`；
- stratified rollout bootstrap 95% CI：**[+1.19, +26.99] pp**。

因此，当前数据已经提供了 `p < 0.05` 的方向性证据，支持 Target Conditioned W/O Gripper Mask 优于 Target Off；但双侧证据仍处于临界位置，结论强度应表述为“有支持证据”，而不是“已完全确定”。

当前推荐实地配置是：

> **History8 HPT Base control-42k + 场景专用 YOLO11n + SAM2.1 Hiera Tiny + query-time optical-flow projection + no gripper self-mask + fail-closed optional target token。**

## 2. 问题背景与建模假设

原始 History8 HPT rollout 已经具备连续采摘、失败后重试等能力，但存在三个与目标选择相关的问题：

1. wrist camera 只有在接近后才能较好地观察果实，top camera 又容易受树枝遮挡，因此无法始终提供可靠的全局目标框；
2. 同一 wrist view 中出现多个相邻果实时，policy 可能在多个目标间缓慢摆动，缺少一致的实例承诺；
3. History8 在 30 Hz 下只覆盖约 233 ms，而一次接近、夹取、放置和再次接近持续数秒，单靠短期视觉历史难以记住之前选择的实例。

本方案没有要求 detector 从 episode 开始就指定目标，而是把任务拆成两个阶段：

```mermaid
flowchart LR
    A["Target Off / learned NULL"] -->|"HPT 隐式完成全局接近"| B["wrist view 出现稳定候选"]
    B --> C["外部模块 commit 一个实例"]
    C --> D["Target On / same-instance tracking"]
    D -->|"有效 close、丢失或超时"| A
```

这个建模的关键不是让 bbox 取代 policy，而是让 bbox 只解决密集目标中的实例一致性：

- 无 target 时，HPT 仍承担搜索和接近；
- 有 target 时，condition 约束接下来应继续操作哪一颗果实；
- tracker 失去可靠观测时 fail closed，恢复为 NULL condition，而不是把不可信框继续输入 policy。

## 3. Target condition 的表示与模型结构

### 3.1 输入定义

每次 HPT query 的 target condition 为：

```text
c_t = [valid, cx, cy, w, h, age_s, vx, vy, vw, vh]
```

其中：

| 字段 | 含义 |
|---|---|
| `valid` | 当前是否存在可用且未过期的 committed target |
| `cx, cy` | 当前 wrist frame 中 bbox 中心的归一化坐标 |
| `w, h` | bbox 的归一化宽高 |
| `age_s` | 最近权威 YOLO/SAM2 测量距当前帧的时间 |
| `vx, vy` | bbox 中心在图像平面的归一化速度 |
| `vw, vh` | bbox 尺寸变化速度 |

速度不是物体的三维世界速度，而是 **bbox 在 wrist image 中的表观速度**。它同时包含机械臂/相机运动、果实相对运动和透视尺度变化。

### 3.2 Optional condition

`OptionalTargetConditionStem` 对 target condition 做显式 gating：

- `valid=1`：10维 condition 经 MLP 编码为一个 256维 token；
- `valid=0`：不让网络自行解释全零 bbox，而是直接选择 learned NULL token；
- full training 中对有效 target 使用 10% condition dropout，让 no-target 路径持续获得训练；
- token 是 current-only，不进入 History8 temporal memory。

基础 policy 保持不变：

| 项目 | 设置 |
|---|---:|
| Backbone | History8 HPT Base |
| Embedding dimension | 256 |
| Transformer blocks | 16 |
| Visual history | top camera + wrist camera，8 steps |
| Action representation | `joint_query_delta` |
| Training action horizon | 100 |
| Target token | current-only，1 token |

### 3.3 已修复的输入 bug

早期实现沿用了 HPT 通用 stem 的正弦位置编码，导致 target condition 在进入 target stem 前被污染：`cx` 和 `w` 被错误加 1 后 clamp，其他维度也发生偏移。

修复后 `OptionalTargetConditionStem.add_input_positional_embedding = False`。target 的10个字段被视为有明确语义的 scalar features，不再被当作空间 token 序列添加 positional embedding。后续所有训练和 rollout 都基于修复后的路径。

实现位置：

- `egomimic/models/target_condition.py`
- `egomimic/hydra_configs/model/hpt_bc_so100_singlearm_joint_load_dual_camera_history8_camera_only_relative_joint_target_condition_base.yaml`

## 4. Target-conditioned 训练数据

### 4.1 人工审核标注

训练标签来自 wrist camera，而不是 top camera。标注流程为：

```text
detector proposal
  → 人工确认 target 与 commitment 时刻
  → 必要时修改 prompt / boundary
  → SAM2 full propagation
  → 人工 review track
  → accepted / skipped
```

最终导出快照：

```text
/home/zxwang/repos/pick-target-annotator/workspace/
  apricot_wrist_target_only_all_single_arm/exports/
  apricot-all-single-arm-target-only-current-2383/
```

| 项目 | 数量/状态 |
|---|---:|
| 原始 LeRobot episodes | 414 |
| accepted target tracks | 2,383 |
| skipped jobs | 113 |
| dense frames | 590,943 |
| accepted mock tracks | 0 |
| exporter validation | PASS |

每个 episode sidecar 提供逐帧对齐的 bbox、valid、visible、confidence、age、velocity 和 track ID。commitment 后仍没有真实观测的前缀帧保持 `target_valid=0`，不从未来帧反向复制 bbox。这与在线 fail-closed 行为一致。

### 4.2 HPT full training

全量实验使用 332 个训练 episode，并从原始 History8 HPT Base 初始化；ResNet18 backbone 冻结并复用已有权重，以避免视觉 backbone 重训带来的数倍训练成本。

训练了两个候选：

| 模型 | 主要差别 | 当前状态 |
|---|---|---|
| control | hard BC；无 counterfactual ranking loss | 已获得 20k、30k、42k；真机使用 42k |
| ranking | control + `0.10` counterfactual ranking weight | 只训练到 5k；未作为本轮真机主模型 |

control 的关键配置：

- LR `2e-5`；
- target stem LR multiplier `5.0`；
- condition dropout `0.10`；
- frozen image backbones；
- bf16；
- maximum 42,000 optimizer steps；
- History8 HPT Base，未使用 Tiny HPT。

真机模型：

```text
outputs/target_condition_history8_332ep_v1/control/step_42000.ckpt
SHA256 b11ca6700bb72b7fe5cc72a970790fa6c55d3d73e6203c725e89f710956814f8
```

ranking-5k 只保留为后续对比候选；现有 rollout 结果不能用于评价 ranking loss。

## 5. 离线实验的演进与结论

### 5.1 13-episode / 300-step plumbing experiment

小规模实验首先验证 optional input 是否能正常工作。修复 positional encoding 后：

- correct/off action MAE：`0.02198`；
- correct/wrong action MAE：`0.00675`；
- target-off MSE 与原 History8 Base 基本一致；
- correct-vs-wrong 的 95% CI 仍跨 0。

结论：valid/NULL 路径和 bbox 信号确实进入了计算图，但 13 episodes / 300 steps 不足以证明实例选择能力。

### 5.2 52-episode / 3k medium experiment

中等规模实验不再使用人工平移的 wrong bbox，而是在同一帧选择另一颗真实 Apricot 作为 target B。共同 valid26 split 包含43个严格筛选的 A/B clips。

主要发现：

- 换成 B 后，decoded action 在 A→B 方向上通常有正投影；
- 五个 checkpoint 的 switch cosine 为 `0.429–0.599`；
- 79.1%–86.0% clips 有正方向投影；
- 但投影幅度只有完整 A→B 距离的 `0.013%–0.030%`；
- A condition 的示范动作 MSE 没有显著优于 B condition。

结论：offline counterfactual 证明模型会响应 target，但当时尚不能证明响应强到足以形成可靠 target commitment。这个结果促成了全量数据训练和后续真机消融，而不是直接把离线 action MSE 当作采摘成功率。

## 6. 在线 detector + tracker

### 6.1 场景专用 YOLO detector

通用 YOLO-World 在真实 rollout 中曾把 gripper 误识别成目标。随后基于现有标注和视频自动构造场景专用 Apricot detection dataset：

| Split | Images | Boxes | Negative images |
|---|---:|---:|---:|
| Train | 13,432 | 21,182 | 2,064 |
| Validation | 1,096 | 1,602 | 168 |
| Test | 1,101 | 1,675 | 173 |
| Total | 15,629 | 24,459 | 2,405 |

模型为 YOLO11n，640 px，GPU 训练，最多60 epochs并 early stop。场景专用 detector 的职责是：

- 在 NO_TARGET 时提出并排序候选；
- 连续多次观测后建立 commitment；
- tracker 进入 LOST_GRACE 时提供重捕获候选；
- 不在已经 committed 时每次重新选择最高分果实。

模型路径：

```text
outputs/apricot_detector/apricot_yolo11n_auto_v1_gpu640/weights/best.pt
SHA256 f8885839a4aaf87465aa65efd2b62736d998e8df527043da38e4f7b109a8619b
```

### 6.2 当前 causal tracking 架构

```mermaid
flowchart LR
    W["30 Hz wrist frames"] --> Y["YOLO candidate acquisition"]
    Y -->|"3 hits + margin + approach evidence"| C["COMMITTED instance"]
    C --> S["SAM2 Tiny streaming memory"]
    S --> A["authoritative anchor"]
    A --> F["LK flow projects anchor to newest frame"]
    F --> H["10-D target condition to HPT"]
    C -->|"close event / stale anchor / invalid geometry"| N["NO_TARGET / NULL token"]
    N --> Y
```

当前实现的重要约束：

1. **SAM2 是身份维护者。** 它拥有持续的视频 memory，并周期性产生权威 mask/bbox。
2. **光流只做时间补偿。** LK flow 将最近 YOLO/SAM2 anchor warp 到最新帧；flow-only 结果不会写回 SAM2 memory，也不会成为新的权威 anchor。
3. **权威观测必须新鲜。** 默认 anchor age 超过 `0.30 s` 时 target fail closed。
4. **光流有几何 sanity checks。** bbox 面积、宽高变化超限时不继续传播。
5. **实例 commitment 不由单帧最高分决定。** 默认要求3次一致 detection，并需要接近证据或足够靠近 gripper 区域。
6. **gripper close 触发 reset。** close 后释放旧 target ID，允许下一次采摘选择新实例。

这和早期“低频 SAM2 + 大部分时间依赖 optical flow”的版本不同。改进后的架构中，SAM2 持续维护实例，光流只桥接 SAM2 完成时间到最新 HPT query frame 的短延迟。

### 6.3 不阻塞 HPT query

Target producer 运行在独立进程中，frame queue 为 overwrite queue；producer 落后时丢弃旧帧，不阻塞30 Hz robot loop。YOLO/SAM2 的 GPU 工作被安排在 HPT query 完成后的 slot，最后一个 phase 留作 guard band。overlay video 和 JSONL 由异步 recorder 写出，不在核心控制路径上做同步编码。

在线输出包括：

- `target_valid`、`target_instance_id`；
- current projected bbox 和速度；
- authoritative anchor bbox、source 和 age；
- YOLO candidates；
- SAM2 mask contours；
- tracker state、per-module latency；
- policy 实际消费 condition 的 debug 状态。

实现位置：

- `egomimic/robot/online_apricot_target_tracker.py`
- `egomimic/robot/pingti_hpt_target_conditioned_receding_rollout.py`
- `egomimic/robot/pingti_hpt_target_conditioned_receding_rollout_async_resnet.py`
- `egomimic/robot/target_condition_visualization.py`

## 7. 真机实验设计

### 7.1 三种对比条件

| 条件 | HPT checkpoint | 在线 condition | Tracker setting |
|---|---|---|---|
| Target Off | control-42k | 始终 NULL | 不启动 online tracker |
| Target Conditioned + mask | control-42k | online bbox | 静态 gripper polygon rejection 开启 |
| Target Conditioned W/O mask | control-42k | online bbox | gripper polygon rejection 关闭 |

Target Off 不是原始非条件 HPT checkpoint，而是 **同一个 optional-target control-42k checkpoint 的 NULL 路径**。因此对比主要隔离“是否提供在线 target condition”，避免模型权重不同成为混杂因素。

### 7.2 评分

- 每次 rollout 记录成功采摘数/初始果实数；
- `0.5` 用于用户定义的部分成功情形；
- 第一轮采用4果或6果，timebox 为1分钟（1,800 steps）；
- 第二轮采用7果，timebox 为1分30秒（2,700 steps）；
- 同一 setup 内果实相对位置尽量保持一致，但塑料枝条会在抓取中发生位移；
- 第二轮采用 ABBA 交替顺序，以降低时间漂移和枝条状态变化的偏差。

Success Rate 衡量单位时间内的总体采摘效果，但不能单独回答“实际抓取的是否就是 committed instance”。后者仍应作为独立的 target-adherence 指标从 overlay 标注。

## 8. 真机结果

### 8.1 第一轮：4/6果，1分钟

#### Target Off

| Run | Score |
|---:|---:|
| 1–10 | 2/4, 2/4, 1/4, 3/4, 3/4, 4/4, 3.5/6, 1/6, 5/6, 4.5/6 |
| Total | **29/48 = 60.42%** |

#### Target Conditioned，with gripper mask

| Run | Score |
|---:|---:|
| 1–10 | 4/4, 3/4, 3.5/4, 2/4, 4/4, 1/6, 4/6, 4/6, 1.5/6, 4/6 |
| 逐行加总 | **31/50 = 62.00%** |
| 原人工 subtotal | **29/50 = 58.00%** |

#### Target Conditioned，without gripper mask

| Run | Score |
|---:|---:|
| 1–10 | 3/6, 4/6, 3/6, 4/6, 4/4, 4/4, 3.5/4, 3/4, 2/4, 2.5/4 |
| 逐行加总 | **33/48 = 68.75%** |
| 原人工 subtotal | **32.5/48 = 67.71%** |

第一轮可以确定的描述性结论为：

```text
Target Conditioned W/O Mask  >  {Target Off, Target Conditioned With Mask}
```

逐行值和人工 subtotal 存在数据审计差异：with-mask 逐行和为31而不是29，无-mask 逐行和为33而不是32.5。在两种口径下无 mask 都是第一轮最高，但 Target Off 与 with-mask 的次序取决于采用哪套记录。无 mask 相对 with-mask 的提升幅度分别约为 `6.75 pp` 或 `9.71 pp`。静态 self-mask 会在果实真正进入夹爪附近时与目标重叠，容易把接近/接触阶段的真实 Apricot 一起拒绝。场景专用 detector 已显著减少 gripper false positive 后，mask 的收益下降，而误拒绝成本仍然存在。

### 8.2 第二轮：7果，1分30秒，改进 tracker，ABBA

#### Target Conditioned W/O Mask

| Run | Success / Total |
|---:|---:|
| 1 | 4/7 |
| 2 | 5.5/7 |
| 3 | 4/7 |
| 4 | 5.5/7 |
| 5 | 2/7 |
| 6 | 6.5/7 |
| 7 | 4/7 |
| 8 | 2/7 |
| 9 | 2/7 |
| 10 | 6/7 |
| **Total** | **41.5/70 = 59.29%** |

Run 6 提前约10秒完成；Run 10 清空全部 Apricot，其中两次计为0.5。

#### Target Off

| Run | Success / Total |
|---:|---:|
| 1 | 2.5/7 |
| 2 | 3/7 |
| 3 | 3.5/7 |
| 4 | 3/7 |
| 5 | 4/7 |
| 6 | 3/7 |
| 7 | 3.5/7 |
| 8 | 0/7 |
| 9 | 4/7 |
| 10 | 2.5/7 |
| **Total** | **29/70 = 41.43%** |

第二轮 Target Conditioned 的优势为 **+17.86 pp**。Target Off 的两个明显失败模式是：机械臂移动到 wrist view 中没有 Apricot 的区域后，直到 timebox 结束仍未恢复。Target Conditioned 仍有较大 run-to-run variance，但出现了接近清空和完全清空的 rollout，说明 condition 不只是提高单次局部抓取，也可能降低长时间失去目标后的停滞风险。

### 8.3 两轮无 mask 结果合并

| Campaign | Target Conditioned W/O Mask | Target Off | Raw difference |
|---|---:|---:|---:|
| 第一轮（逐行加总） | 33/48 = 68.75% | 29/48 = 60.42% | +8.33 pp |
| 第二轮 | 41.5/70 = 59.29% | 29/70 = 41.43% | +17.86 pp |
| 直接合并（逐行加总） | **74.5/118 = 63.14%** | **58/118 = 49.15%** | **+13.98 pp** |

若采用原人工 subtotal `32.5/48`，则合并结果为 `74/118 = 62.71%`，差异为 `+13.56 pp`。在进入论文表格或正式报告前，应回看原视频，确认第一轮无 mask 中哪一行需要扣除0.5分。with-mask 的两分差异也需要单独核对，但不参与后面的 Target Conditioned W/O Mask vs Target Off 显著性检验。

两个 campaign 的差异方向一致。第二轮更困难，7果 setup 在固定 timebox 下存在明显的吞吐量上限，因此不能简单用两个 campaign 的 raw SR 高低判断 tracker 是否退化；主要对比必须在同一 campaign 内完成。

## 9. 统计检验

### 9.1 为什么不能把118颗果直接当作独立样本

同一 rollout 内的多个果实共享：

- 相同初始枝条布局；
- 相同机器人状态；
- 前序采摘导致的枝条位移；
- 同一 policy trajectory 和剩余 timebox。

因此，果实结果存在 cluster correlation。把118个机会直接当作独立 Bernoulli trials 会产生 pseudoreplication，并把 p-value 估计得过小。

### 9.2 主要检验

主要分析将每次 rollout 的 `success/total` 作为一个独立观测，并在两个 campaign 内分别置换10个 Target Conditioned 与10个 Target Off 标签，再合并 campaign effect。下表以逐行 score 为输入，而不是使用存在算术冲突的手写 subtotal。

| Metric | Result |
|---|---:|
| 第一轮 mean rollout-rate difference | +10.00 pp |
| 第二轮 mean rollout-rate difference | +17.86 pp |
| Equal-campaign adjusted effect | **+13.93 pp** |
| Exact stratified permutation，单侧 | **p = 0.0254** |
| Exact stratified permutation，双侧 | p = 0.0508 |
| Stratified bootstrap 95% CI | **[+1.19, +26.99] pp** |
| Campaign-adjusted HC3 regression，单侧 | p = 0.0296 |
| Campaign-adjusted HC3 regression，双侧 | p = 0.0592 |

如果第一轮无 mask 的正确总数确实是32.5，即10行中的某一行应减少0.5，根据扣分发生在4果还是6果 run，重新执行同一精确检验得到：adjusted effect 为 `+13.30–13.51 pp`，单侧 `p = 0.0289–0.0333`。因此数据审计会改变精确点估计，但不会改变 `p<0.05` 的单侧结论。

解释：

- 若实验假设在分析前就是 `Target Conditioned > Target Off`，单侧检验合理，当前结果达到 `p < 0.05`；
- 若使用无方向的双侧检验，结果非常接近但略高于0.05；
- paired-by-run-number 检验得到更小的 p-value，但相同 Run ID 不一定构成严格配对，因此不作为主结果；
- 把半颗果作为独立统计单元会得到约 `p=0.002`，这是偏乐观结果，不应写作主要证据。

### 9.3 统计结论的准确表述

推荐表述：

> 在两轮共40次 rollout 中，Target Conditioned W/O Gripper Mask 相对 Target Off 的 campaign-adjusted rollout success-rate 提升约13.3–13.9个百分点。按预先指定的方向性假设进行分层精确置换检验，差异达到统计显著（单侧 p=0.025–0.033）；以逐行记录为准的双侧检验处于临界水平（p=0.051）。

不推荐表述：

> Target Conditioned 已被最终证明在所有条件下更好。

## 10. 各方案的优劣

### Target Off

优点：

- 不依赖 detector/tracker，系统最简单；
- 没有感知延迟或错误 target 干扰；
- 第一轮仍达到60.42%，说明 optional model 的 NULL 路径保留了基础采摘能力。

缺点：

- 密集目标中没有显式实例承诺；
- 进入无果 wrist view 后可能长时间不 recovery；
- 第二轮固定 timebox 下吞吐量明显低于 Target Conditioned。

### Target Conditioned with gripper mask

优点：

- 能拒绝明显位于静态机器人区域中的 detector/SAM false positive；
- 对早期通用 detector 把 gripper 当成果实的问题有直接防护。

缺点：

- 静态二维 polygon 不能区分“mask 覆盖了 gripper”与“真实果实正在 gripper 前方”；
- target 越接近夹取位置，越容易与 self-mask 重叠；
- 第一轮人工 subtotal 为58%，逐行加总则为62%；其与 Target Off 的相对次序尚需核对，但两种口径都低于无 mask 条件。

### Target Conditioned without gripper mask

优点：

- 两轮实验均优于各自的 Target Off；
- 不在最关键的接触前阶段误拒绝真实 target；
- 场景专用 YOLO、SAM2 identity memory 和 anchor-age fail-closed 已共同降低 gripper drift 风险；
- 合并后得到单侧 `p<0.05` 的优势证据。

缺点：

- 仍可能受到 detector false positive、SAM2 mask expansion 和遮挡影响；
- run-to-run variance 较大；
- 当前 Success Rate 没有系统记录 committed-instance adherence；
- 后几次 rollout 可能复用了 run ID，导致视频与人工评分行不能全部一一自动对应。

## 11. 推荐的实地 setup

### 11.1 推荐配置

1. 使用 `control/step_42000.ckpt`；
2. top camera index `0`，wrist camera index `2`；
3. 使用场景专用 YOLO11n `best.pt`，不要退回通用 YOLO-World；
4. 使用 SAM2.1 Hiera Tiny 的 causal streaming memory；
5. SAM2 约5 Hz运行，LK flow 只负责投影到最新 query frame；
6. 关闭 gripper self-mask；
7. 保留 anchor age、bbox area/dimension sanity checks 和 fail-closed；
8. overlay video、tracker JSONL 和 rollout JSONL 全部启用；
9. 每次运行生成新的目录/Run ID，禁止复用输出路径。

### 11.2 Target Conditioned 命令中的关键差异参数

在通用 History8 rollout 参数基础上增加：

```bash
--online-target-tracker \
--target-yolo-model outputs/apricot_detector/apricot_yolo11n_auto_v1_gpu640/weights/best.pt \
--target-detector-device cuda:0 \
--target-detector-image-size 640 \
--target-detector-confidence 0.20 \
--target-detector-interval 5 \
--target-sam2-checkpoint /home/zxwang/models/sam2/checkpoints/sam2.1_hiera_tiny.pt \
--target-sam2-image-size 512 \
--target-tracker-device cuda:0 \
--target-sam-interval 6 \
--target-acquisition-hits 3 \
--no-target-gripper-self-mask
```

Target Off 使用同一个 target-conditioned checkpoint，但不传 `--online-target-tracker` 和 `--target-snapshot`；consumer 会输出 learned NULL condition。

## 12. 当前结论的边界与下一步

### 已经支持的结论

1. Optional target 建模可行；没有 target 时，History8 HPT Base 仍能完成采摘。
2. target condition 确实进入 policy，而不是被完全忽略。
3. 场景专用 detector 比通用 detector 更适合当前塑料 Apricot setup。
4. 静态 gripper self-mask 在当前系统中负收益明显，应默认关闭。
5. 两轮真机实验均显示 Target Conditioned W/O Mask 优于 Target Off；合并后有单侧 `p<0.05` 的证据。

### 尚未完全支持的结论

1. 还没有系统量化“抓到的果实是否就是 committed instance”；
2. 不能把当前结果直接外推到真实枣树或不同光照/遮挡条件；
3. 不能根据现有 rollout 判断 ranking-5k 是否优于 control-42k；
4. 双侧统计检验尚未稳定低于0.05；
5. 两轮无 mask 使用了不同阶段的 tracker，实现合并估计的是“Target Conditioned 方案族”的总体效果，不是只针对最终 tracker 的纯粹 treatment effect。

### 下一轮建议

下一轮不需要立即扩大训练，而应优先提高 evaluation quality：

1. 固定7果布局，继续使用 ABBA 或随机 block order；
2. 每个条件再增加约10–20个独立 rollout；
3. 每次自动创建唯一 run directory，并把 condition、commit/hash、tracker配置写入 manifest；
4. 除 Success Rate 外增加：
   - committed target count；
   - committed target 实际被抓取的比例；
   - ID switch 次数；
   - false commitment 次数；
   - lost-target recovery time；
   - picks/minute 和 time-to-first-pick；
5. 对失败进行互斥分类：policy miss、detector miss、wrong commitment、SAM drift、flow rejection、target stale、no-target non-recovery；
6. 在塑料 Apricot 结论稳定后，再进入真实枣场景 domain adaptation。

## 13. 关键文件索引

| 内容 | 路径 |
|---|---|
| 总体小规模实验方案 | `docs/target_conditioned_history8_base_experiment.md` |
| 中等规模离线结果 | `docs/target_conditioned_history8_base_medium_results.md` |
| 标注总结 | `/home/zxwang/repos/pick-target-annotator/docs/apricot_target_annotation_summary.md` |
| Optional target stem | `egomimic/models/target_condition.py` |
| Online producer | `egomimic/robot/online_apricot_target_tracker.py` |
| Target-conditioned rollout | `egomimic/robot/pingti_hpt_target_conditioned_receding_rollout.py` |
| Async ResNet rollout entry | `egomimic/robot/pingti_hpt_target_conditioned_receding_rollout_async_resnet.py` |
| Overlay recorder | `egomimic/robot/target_condition_visualization.py` |
| Full control config | `egomimic/hydra_configs/train_zarr_pingti_target_condition_history8_base_full_control.yaml` |
| Full ranking config | `egomimic/hydra_configs/train_zarr_pingti_target_condition_history8_base_full_ranking.yaml` |
| Detector dataset manifest | `data/apricot_yolo_auto_v1/manifest.json` |
| Detector training result | `outputs/apricot_detector/apricot_yolo11n_auto_v1_gpu640/` |
| Full HPT checkpoints | `outputs/target_condition_history8_332ep_v1/` |
| Rollout videos/logs | `logs/pingti_hpt/rollout_videos/` |
