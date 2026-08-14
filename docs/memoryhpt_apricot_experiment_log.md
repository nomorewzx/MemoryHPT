# MemoryHPT 悬挂杏子实验记录

最后更新：2026-08-14 CST

本文记录 SO100 悬挂杏子抓取任务上已经完成和正在进行的 MemoryHPT
实验。模型结构和 rollout 数据流见
[hpt_temporal_history.md](hpt_temporal_history.md)，预计算视觉特征方案见
[precomputed_resnet18_feature_training.md](precomputed_resnet18_feature_training.md)。

## 1. 记录口径

- `Success Score = 1`：完成摘取并放入篮子。
- `Success Score = 0.7`：成功摘下，但没有放入篮子。
- `Success Score = 0.5`：完成关键中间阶段，例如把杏子置于 gripper
  中间或已经夹住，但未完成摘取。
- `Success Score = 0`：失败。
- “严格成功率”只统计 `Score = 1`；“非零率”统计所有 `Score > 0`。
- 表中的 training loss 是 Lightning 记录的 epoch 平均训练 loss，不是指定
  checkpoint 上的 validation loss。当前实验没有 validation，因此不能用该数值单独
  判断泛化能力，也不应跨输入架构直接比较 loss 的绝对大小。
- Rollout 数量仍然较少，且没有随机化、盲测或独立重复训练。这里的统计用于工程决策，
  暂不作为论文级显著性结论。

## 2. 数据集快照

| 数据快照 | Episodes | Frames | 30 Hz 时长 | 用途 |
| --- | ---: | ---: | ---: | --- |
| 原始 swing 数据 | 152 | 54,869 | 约 30.48 min | 第一轮 scratch 15k |
| 0807 新增数据 | 27 | 7,983 | 约 4.44 min | 增量数据 |
| merged 0807 | 179 | 62,852 | 约 34.92 min | 两个 5k finetune 和后续 20k 消融 |

原始数据的数量由 merged 快照减去 0807 增量得到。当前 merged 数据目录是：

```text
/home/zxwang/egoverse-zarr/so100-pick-apricot-swing-joint-load-dual-camera
```

## 3. 模型变体

| ID | Current input | TemporalMemory input / sampling | ResNet18 | 训练图像增强 |
| --- | --- | --- | --- | --- |
| C | 双相机、joint position、joint load | 无 | trainable | ColorJitter + ImageNet normalize |
| H16-full | 双相机、joint position、joint load | 双相机、joint position、joint load、executed action | trainable | ColorJitter + ImageNet normalize |
| H16-camera-trainable | 双相机、joint position、joint load | 仅双相机 | trainable | ColorJitter + ImageNet normalize |
| H16-camera-cached | 双相机、joint position、joint load | 仅双相机 | frozen ImageNet backbone | 无在线 ColorJitter；预计算 feature |
| H8-camera-trainable | 双相机、joint position、joint load | 仅双相机；连续 8 点，`t-7, ..., t` | trainable | ColorJitter + ImageNet normalize |
| H16-stride2-camera-trainable | 双相机、joint position、joint load | 仅双相机；间隔采样 8 点，`t-14, t-12, ..., t` | trainable | ColorJitter + ImageNet normalize |

H16-full、H16-camera-trainable 和 H16-camera-cached 使用长度 16 的 causal history；
H8 与 H16 stride 2 的实际输入长度都是 8。所有 history 变体都使用 TemporalMemory。
Camera-only 并不删除当前时刻的 joint position/load，只是不让它们进入历史窗口；同时
也不使用 executed-action history。

`H16-stride2-camera-trainable` 这个名称表示约 16-control-step 的时间覆盖范围，并不表示
模型实际接收 16 个历史采样点。其 `history_horizon=8, history_stride=2`，因此实际输入
8 个双相机采样点。30 Hz 下，H8 连续窗口跨约 233 ms，H16 stride 2 跨约 467 ms，
连续 H16 跨约 500 ms。

## 4. 训练结果汇总

| 实验 | 数据与训练方式 | Effective batch | 最后记录的 train loss | 耗时/状态 | Checkpoint |
| --- | --- | ---: | ---: | --- | --- |
| C scratch 15k | 原始数据，scratch 15k | 24 | 0.03094 | 约 1 h 54 min | `logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_scratch15k_2026-07-26_15-54-32/checkpoints/step_15000.ckpt` |
| H16-full scratch 15k | 原始数据，scratch 15k | 24 | 0.03483 | 约 21 h 56 min | `logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_scratch15k_2026-08-05_21-44-44/checkpoints/step_15000.ckpt` |
| C finetune 5k | 从 C 15k 初始化，在 merged 0807 上训练 5k，LR `3e-5` | 24 | 0.02619 | 约 34 min | `logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_currentonly_merged0807_from15k_finetune5k_2026-08-08_18-49-19/checkpoints/step_5000.ckpt` |
| H16-full finetune 5k | 从 H16-full 15k 初始化，在 merged 0807 上训练 5k，LR `3e-5` | 24 | 0.02753 | 约 10 h 34 min | `logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_merged0807_from15k_finetune5k_2026-08-07_22-14-16/checkpoints/step_5000.ckpt` |
| H16-camera-cached scratch 20k | merged 0807，预计算 ResNet18 feature，micro batch 24 × accumulation 1 | 24 | 0.03391 | 约 2 h 05 min，完成 | `logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_precomputed_resnet18_scratch20k_mb24x1_2026-08-09_17-31-22/checkpoints/step_20000.ckpt` |
| H16-camera-trainable scratch 20k | merged 0807，Vast RTX 5090，micro batch 8 × accumulation 3，4 workers | 24 | 0.02208 | 完成 | `logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_scratch20k_vast_2026-08-09/checkpoints/step_20000.ckpt` |
| H8-camera-trainable scratch 20k | merged 0807，Vast RTX 5090，micro batch 8 × accumulation 3，4 workers | 24 | 0.02131 | 约 6 h 09 min，完成 | `logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history8_camera_only_scratch20k/checkpoints/step_20000.ckpt` |
| H16-stride2-camera-trainable scratch 20k | merged 0807，Vast RTX 5090，micro batch 8 × accumulation 3，4 workers | 24 | 0.02103 | 约 6 h 16 min，完成 | `logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_stride2_camera_only_scratch20k/checkpoints/step_20000.ckpt` |

H16-camera-cached 的 loss 变化为：

```text
1.61699 -> 0.18468 -> 0.13645 -> 0.10993
        -> 0.06644 -> 0.04432 -> 0.03760 -> 0.03391
```

H16-camera-trainable 的 loss 变化为：

```text
0.18989 @ 5,118
0.13128 @ 7,737
0.09698 @ 10,356
0.04787 @ 12,975
0.03411 @ 15,594
0.02568 @ 18,213
0.02208 @ 19,999
```

H8-camera-trainable 与 H16-stride2-camera-trainable 的 epoch 平均 loss 如下：

```text
step       2,618    5,237    7,856   10,475   13,094   15,713   18,332   19,999
H8       1.53071  0.17250  0.12904  0.08010  0.04329  0.03094  0.02405  0.02131
H16-s2   1.50053  0.17573  0.12755  0.08460  0.04366  0.03073  0.02383  0.02103
```

两条 loss 曲线几乎重合，但后文的实机 rollout 表现差异很大。这再次说明 imitation
training loss 只能反映训练分布上的 action-fitting，不能代替闭环控制评估。

## 5. 第一轮 rollout：原始数据 scratch 15k

### 5.1 Current-only

| Rollout ID | Score | Note |
| ---: | ---: | --- |
| 1 | 0.5 |  |
| 2 | 0 | 杏子被碰下，没有观察到 gripper close |
| 3 | 0 | 无法将杏子置于 gripper 中间 |
| 4 | 0 | 用 gripper 下端碰掉杏子；没有稳定对中，也没有 close |
| 5 | 0.5 | 已夹住杏子，但无法摘下 |
| 6 | 0 | 无法将杏子置于 gripper 中间；最长 450 steps/15 s |
| 7 | 0 | 无法将杏子置于 gripper 中间；最长 450 steps/15 s |

汇总：`1.0/7`，平均分 `0.143`，严格成功率 `0/7`，非零率 `2/7`。

### 5.2 Full History 16

| Rollout ID | Score | Note |
| ---: | ---: | --- |
| 1 | 0.5 | 杏子位于 gripper 中间偏下，未能摘下，最终碰落 |
| 2 | 0.5 | 杏子位于 gripper 中间偏下，未能摘下，最终碰落 |
| 3 | 0.5 | 杏子位于 gripper 中间偏下，未能摘下，最终碰落 |
| 4 | 0.7 | 成功摘下，但没有放入篮子 |
| 5 | 0.5 | 杏子位于 gripper 中间偏下，未能摘下，最终碰落 |
| 6 | 0.5 | 杏子位于 gripper 中间偏下，未能摘下，最终碰落 |
| 7 | 0 | 无法将杏子置于 gripper 中间 |

汇总：`3.2/7`，平均分 `0.457`，严格成功率 `0/7`，非零率 `6/7`。

第一轮的工程观察是：H16-full 更经常找到杏子并完成 gripper 对中，但抓紧、摘取和
放置仍然是主要失败阶段。

## 6. 第二轮 rollout：merged 0807 finetune 5k

### 6.1 Full History 16

| Rollout ID | Score | Note |
| ---: | ---: | --- |
| 1 | 1 |  |
| 2 | 1 |  |
| 3 | 0.7 | 成功摘下，但没有放入篮子 |
| 4 | 1 |  |
| 5 | 1 |  |
| 6 | 0.7 | 成功摘下，但没有放入篮子 |
| 7 | 1 |  |
| 8 | 1 | 明显晃动 |
| 9 | 0 | 明显晃动；触碰后杏子位于 gripper 右外侧 |
| 10 | 1 | 明显晃动 |

汇总：`8.4/10`，平均分 `0.840`，严格成功率 `7/10`，非零率 `9/10`。
在标注为“明显晃动”的 3 次中，严格成功 `2/3`。

### 6.2 Current-only

| Rollout ID | Score | Note |
| ---: | ---: | --- |
| 1 | 0.5 | 已将杏子置于 gripper 中间，但没有正确 close |
| 2 | 0.5 | 已将杏子置于 gripper 中间，但没有正确 close |
| 3 | 0 |  |
| 4 | 1 |  |
| 5 | 1 |  |
| 6 | 0.5 | 已将杏子置于 gripper 中间，但没有正确 close |
| 7 | 0 |  |
| 8 | 0 | 明显晃动 |
| 9 | 1 |  |
| 10 | 0 | 明显晃动；触碰后杏子位于 gripper 右外侧 |

汇总：`4.5/10`，平均分 `0.450`，严格成功率 `3/10`，非零率 `6/10`。
在标注为“明显晃动”的 2 次中，严格成功 `0/2`。

### 6.3 同轮直接对比

| 指标 | Current-only | Full History 16 | H16 - Current |
| --- | ---: | ---: | ---: |
| 总分 | 4.5/10 | 8.4/10 | +3.9 |
| 平均分 | 0.450 | 0.840 | +0.390 |
| 严格成功率 | 30% | 70% | +40 pp |
| 非零率 | 60% | 90% | +30 pp |

这轮结果强烈支持 TemporalMemory/history 对该动态任务有实际收益，尤其是在目标摆动时。
但样本量只有每模型 10 次，尚不能写成具有统计显著性的最终结论。

## 7. 两轮结果的描述性合并

| 指标 | Current-only | Full History 16 | H16 - Current |
| --- | ---: | ---: | ---: |
| 总分 | 5.5/17 | 11.6/17 | +6.1 |
| 平均分 | 0.324 | 0.682 | +0.359 |
| 严格成功 | 3/17 | 7/17 | +4 次 |
| 非零结果 | 8/17 | 15/17 | +7 次 |

该合并仅用于观察结果方向是否跨轮次一致。两轮使用了不同 checkpoint：第一轮是原始数据
scratch 15k，第二轮是 merged 0807 finetune 5k，因此不能把 17 次当作同一个固定模型的
独立同分布试验。两轮方向一致：H16-full 的平均分和非零率都高于 current-only。

## 8. Camera-only + frozen/cached ResNet 联合变体

该实验同时改变了多个变量：

1. history 从 camera + joint position + load + executed action 改为 camera-only；
2. ResNet18 从 trainable 改为 frozen ImageNet backbone；
3. 删除在线 ColorJitter，训练改读预计算 FP16 feature；
4. 使用 merged 数据 scratch 20k，而最佳 H16-full 是 15k + finetune 5k 的路径。

因此它不是纯粹的 camera-only 消融，也不是纯粹的 freeze/unfreeze 消融。

截至当前已经完成 7 次有效 rollout，第 8 行尚未记录结果，因此不计入分母：

| Rollout ID | Score | Note |
| ---: | ---: | --- |
| 1 | 1 |  |
| 2 | 0.5 | 将杏子置于 gripper 中间，但没有 close |
| 3 | 0 |  |
| 4 | 0 |  |
| 5 | 0 |  |
| 6 | 0 |  |
| 7 | 0 |  |

汇总：`1.5/7`，平均分 `0.214`，严格成功率 `1/7`，非零率 `2/7`。

若按上一轮的 10 次 protocol 继续，即使第 8--10 次全部成功，最终总分最多也是
`4.5/10`，仍会低于 H16-full 的
`8.4/10`。目前只能得出“camera-only + frozen/cached ResNet 这个组合效果较差”，不能判断
性能下降分别由 frozen ResNet、删除非视觉 history、删除图像增强或训练路径中的哪一项导致。

## 9. Vast trainable-ResNet camera-only 单变量消融

目标模型是 **trainable ResNet + camera-only History 16**。它保留原始 RGB、trainable
ResNet18 和在线 ColorJitter，仅从 TemporalMemory 中删除 joint/load/action history，因而是
判断非视觉 history 是否贡献性能的关键实验。

训练已于 2026-08-10 01:19:47 CST 正常完成：

- 状态：达到 `20,000/20,000` steps；
- 最终 epoch 平均 loss：`0.02208 @ step 19,999`；
- 速度：约每 2,500 steps 用 1 h 27 min；
- 未发现 Traceback、CUDA OOM 或 NaN；
- `step_20000.ckpt` 和 `last.ckpt` 均已验证为 `global_step=20000`。

远端 run 目录：

```text
/workspace/MemoryHPT_train/logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_scratch20k
```

远端 artifact：

```text
oss://egovideozxwang/memoryhpt-training-artifacts/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_scratch20k/
```

最终 checkpoint：

```text
/home/zxwang/repos/fork_egoverse/EgoVerse/logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_scratch20k_vast_2026-08-09/checkpoints/step_20000.ckpt
```

```text
oss://egovideozxwang/memoryhpt-training-artifacts/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_scratch20k/checkpoints/step_20000.ckpt
```

Checkpoint 大小为 558,054,626 bytes，SHA-256 为：

```text
5fe83cf6dc9111b4d61aa411ab3c78fd3aa8da55cdd3ac6de045b409463cc92e
```

运维事件：训练完成后，自动退租 watcher 成功验证了本地 20k checkpoint，但最终 OSS
同步超过了预设的 30 分钟超时。Watcher 按 fail-closed 规则 stop 了实例，导致
`step_20000.ckpt` 的 multipart 上传中断；`last.ckpt` 已完整上传。2026-08-10 08:27 CST
从 OSS 的 `last.ckpt` 恢复并验证 `global_step=20000` 后，已补传标准命名的
`step_20000.ckpt`，完成 OSS 回读 SHA-256 校验，并清理两条未完成 multipart upload。

恢复记录位于 OSS 根目录的 `recovery_success.json`。

### 9.1 Rollout 结果

| Rollout ID | Score | Note |
| ---: | ---: | --- |
| 1 | 1 |  |
| 2 | 0.7 | 成功摘下，但没有放入篮子 |
| 3 | 1 |  |
| 4 | 1 |  |
| 5 | 1 |  |
| 6 | 1 |  |
| 7 | 1 |  |
| 8 | 1 | 明显晃动；机械臂有暂停等待迹象，第一次未抓住，调整后成功 pick and place |
| 9 | 1 | 明显晃动；机械臂有暂停等待迹象，待晃动幅度变小后成功 pick and place |
| 10 | 1 | 明显晃动；机械臂有暂停等待迹象，待晃动幅度变小后成功 pick and place |

汇总：总分 `9.7/10`，平均分 `0.970`，严格成功率 `9/10`，非零率 `10/10`。
这是当前所有已记录模型中的最高平均分。三次明确标注为
“明显晃动”的 rollout 全部严格成功（`3/3`）。

原始人工汇总曾写作 `9.3/10`；按上表逐行分数重新计算为 `9.7/10`，本文统一采用可审计的
逐行复算结果。

“暂停等待”是重要的定性现象，但仅凭人工观察不能证明模型显式估计了摆动状态。后续可将
录像与 rollout JSONL 中的 action command 对齐，检查暂停期间是否输出近零速度/小幅动作，
以及重新接近是否发生在视觉摆幅下降之后。

### 9.2 与现有模型的同轮级汇总对比

| 模型 | 训练方式 | 平均分 | 严格成功率 | 非零率 |
| --- | --- | ---: | ---: | ---: |
| Current-only | 15k + merged finetune 5k | 0.450 | 3/10 | 6/10 |
| H16-full | 15k + merged finetune 5k | 0.840 | 7/10 | 9/10 |
| H16-camera-trainable | merged scratch 20k | **0.970** | **9/10** | **10/10** |
| H16-camera-cached | merged scratch 20k | 0.214 | 1/7 | 2/7 |

H16-camera-trainable 相比 H16-full 高 `0.13` 平均分，相比 current-only 高 `0.52`。
但它与 H16-full 的初始化/数据暴露顺序不同，而且每个模型只有一次训练 seed 和少量 rollout，
因此目前可以说“camera-only visual history 足以得到当前最佳结果”，不能进一步断言
joint/load/action history 无效或有害。

H16-camera-trainable 与 H16-camera-cached 都是 merged 数据上 camera-only scratch 20k，
两者的巨大差距说明冻结/预计算视觉路径、缺少在线 ColorJitter 或相关训练差异至少有一项
严重影响了效果。由于这两个变化仍然绑定在一起，也不能把全部差距单独归因给 ResNet freeze。

## 10. History 长度与采样步幅消融

### 10.1 实验设置

这一轮比较以下三个 camera-only、trainable-ResNet 模型：

| 简称 | 实际历史采样 | 时间覆盖（30 Hz） | 训练 |
| --- | --- | ---: | --- |
| H8 | 8 个连续采样点：`t-7, ..., t` | 约 233 ms | merged 0807，scratch 20k |
| H16-s2 | 8 个间隔采样点：`t-14, t-12, ..., t` | 约 467 ms | merged 0807，scratch 20k |
| H16 | 16 个连续采样点：`t-15, ..., t` | 约 500 ms | merged 0807，scratch 20k |

三者都只把双相机放入 TemporalMemory；当前时刻的 joint position/load 仍保留，历史
joint/load/action 均不使用。TemporalMemory 都使用 16 个 learned memory queries、2 层
cross-attention，其余核心模型配置保持一致。H8 和 H16-s2 使用相同 seed、effective batch
24 和 20k optimizer steps；H16 是第 9 节已经完成的 20k checkpoint。

由于悬挂杏子的物理位置、初始摆动和每次复位不能精确复制，以下属于“相同位置区域、相同
rollout 参数”的 follow-up，而不是严格逐次配对的随机盲测。H16 的这一轮结果不能与第
9.1 节不同摆位下的 `9.7/10` 直接合并。

### 10.2 H8 rollout

| Rollout ID | Score | Note |
| ---: | ---: | --- |
| 1 | 0.5 |  |
| 2 | 0.7 |  |
| 3 | 0.7 |  |
| 4 | 1 |  |
| 5 | 0.5 |  |
| 6 | 1 |  |
| 7 | 1 |  |
| 8 | 0.5 |  |
| 9 | 0.7 |  |
| 10 | 0.7 |  |
| 11 | 1 | 明显晃动 |
| 12 | 1 | 明显晃动 |
| 13 | 1 | 明显晃动 |

汇总：总分 `10.3/13`，平均分 `0.792`，严格成功率 `6/13`（46.2%），非零率
`13/13`（100%）。三次明确标注为明显晃动的 rollout 均严格成功（`3/3`）。

### 10.3 H16 stride 2 rollout

| Rollout ID | Score | Note |
| ---: | ---: | --- |
| 1 | 0.7 |  |
| 2 | 0 |  |
| 3 | 0 |  |
| 4 | 0 |  |
| 5 | 1 |  |
| 6 | 0.5 |  |
| 7 | 0 |  |

汇总：总分 `2.2/7`，平均分 `0.314`，严格成功率 `1/7`（14.3%），非零率
`3/7`（42.9%）。该组只完成 7 次，样本量小于另外两组。

### 10.4 H16 在 H8 摆位区域的重新测试

| Rollout ID | Score | Note |
| ---: | ---: | --- |
| 1 | 0.7 |  |
| 2 | 0.7 |  |
| 3 | 0.7 |  |
| 4 | 0.7 |  |
| 5 | 0.7 |  |
| 6 | 0.5 |  |
| 7 | 0.7 |  |
| 8 | 1 |  |
| 9 | 1 |  |
| 10 | 0.5 |  |
| 11 | 1 | 明显晃动 |
| 12 | 1 |  |
| 13 | 1 | 明显晃动 |

汇总：总分 `10.2/13`，平均分 `0.785`，严格成功率 `5/13`（38.5%），非零率
`13/13`（100%）。两次明确标注为明显晃动的 rollout 均严格成功（`2/2`）。

### 10.5 同轮描述性比较

| 模型 | Rollouts | 总分 | 平均分 | 严格成功率 | 非零率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| H8 | 13 | 10.3/13 | **0.792** | **6/13（46.2%）** | **13/13（100%）** |
| H16 | 13 | 10.2/13 | 0.785 | 5/13（38.5%） | 13/13（100%） |
| H16-s2 | 7 | 2.2/7 | 0.314 | 1/7（14.3%） | 3/7（42.9%） |

这轮数据支持以下工程判断：

1. H8 与连续 H16 基本持平：平均分只差 `0.008`，两者非零率都是 100%。当前数据不支持
   “16 个连续历史点优于 8 个”的结论；对该位置区域，约 233 ms 的密集视觉历史可能已经
   包含足够的短期运动信息。
2. H16-s2 明显较差。它与 H8 的实际输入采样点数相同、与 H16 的时间覆盖接近，而且训练
   loss 与 H8 几乎重合，因此问题不像是简单的优化失败。可能原因包括隔帧采样损失短时运动
   连续性、相邻帧速度线索变弱，或模型/rollout 对 stride 的敏感性。
3. 仍不能把 H16-s2 的下降确定归因于 stride：该组只有 7 次 rollout，且测试顺序、杏子
   精确位置和初始摆幅没有随机化控制。需要 matched reset 和更多重复才可形成统计结论。
4. 在 H8 与 H16 效果相当的前提下，H8 训练和 rollout 的视觉历史计算/缓存更少，因此选用
   H8 进入“PingTi 连续采摘多个杏子”任务是合理的工程选择。

### 10.6 摆位泛化与可能的过拟合

H16-camera-trainable 曾在第 9.1 节的原位置取得 `9.7/10`，但随后更换位置后出现：

- New Position 1：`0/2`；
- New Position 2：`0/3`；
- 在第三个新位置也观察到策略反复向近似固定方向/位置移动，但没有记录成完整的定量
  rollout 表，因此不计入 `0/5`。

在 H8 本轮位置区域重新测试同一个 H16 checkpoint 时，平均分下降到 `0.785`。这些结果
说明模型对目标空间位置/场景分布非常敏感，与 position-specific overfitting 或训练数据位置
覆盖不足一致；但由于相机姿态、枝条形态、初始摆幅和 rollout 顺序没有严格控制，目前应称为
“强烈的分布依赖证据”，而不是已经证明的单一过拟合机制。

另有 10k、15k、20k H16 checkpoints 的人工比较：20k 的运行稳定性与成功率观察上更高；
由于没有留下逐次 score 表，此观察只作为定性记录，不纳入上述汇总。

## 11. 当前结论与下一步

当前可以支持的结论：

1. 在两轮 rollout 中，H16-full 相比 current-only 都显示出更强的目标定位和任务完成能力；
2. 在 merged 0807 finetune 对比中，H16-full 为 `8.4/10`，current-only 为 `4.5/10`，
   是目前最强的直接对比证据；
3. camera-only + frozen/cached ResNet 仅为 `1.5/7`，说明该联合简化不能替代现有
   H16-full，但不能据此确定是哪项改动造成下降；
4. trainable ResNet + camera-only History 16 在原摆位达到 `9.7/10`，说明 visual
   history 本身足以在本任务中产生很强的策略，但 matched-position follow-up 只有
   `10.2/13`，且新位置为 `0/5`，因此不能把 `9.7/10` 解释为跨位置泛化能力；
5. 三次明显晃动场景均成功，且观察到暂停等待/重新调整行为，是 Visual History 帮助动态
   目标处理的有价值定性证据，后续应通过 action log 和更多受控 rollout 验证；
6. H8 与连续 H16 在本轮位置区域的平均分分别为 `0.792` 和 `0.785`，目前没有证据表明
   连续 H16 优于 H8；
7. H16 stride 2 只有 `0.314`，但其 loss 与 H8 几乎相同，说明 training loss 与 rollout
   成功率并不单调对应，所有架构判断必须以相同 protocol 的实机 rollout 为准。

下一步优先级：

1. 保留本轮对应录像/JSONL，并对“暂停等待”片段进行 action/视觉时序对齐；
2. 对 H16-camera-trainable 增加受控的明显摆动 rollout，并与 current-only/H16-full
   使用匹配的初始摆幅和随机顺序进行对比；
3. 在下一任务优先采用 H8，同时扩大目标位置、枝条、相机视角和初始摆幅的覆盖；
4. 根据结果决定是否继续做 `camera + action`、`camera + load`、`camera + proprio`
   的逐模态消融；
5. 若要单独判断冻结 ResNet 的影响，补充 matched no-ColorJitter baseline，或构建
   H16-full + frozen/cached ResNet；
6. 后续正式比较应固定目标位置分层、初始摆幅分层、相机、Q/R/blend、安全阈值、最大
   rollout 时间和评分规则，并增加随机种子与 rollout 数量。
