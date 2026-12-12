# MemoryHPT 实机实验报告：History vs Current Only

最后更新：2026-08-16 CST

这份报告围绕一个主问题组织：**机器人策略能否从短期视觉历史中获益，而不只依赖当前观测？**

我们在两个实机任务上逐步回答这个问题：

1. **Swing Apricot（SO100，小数据集）**：验证 History 相比 Current Only 是否有效，并筛选
   History 的窗口、模态和视觉 encoder 配置。
2. **连续采摘多个 Apricot（PingTi，5.381 h 数据）**：沿用 Experiment 1 得到的 History8
   recipe，引入 query-relative joint action，再次做 History vs Current Only 对比。

模型结构与 rollout 数据流见 [hpt_temporal_history.md](hpt_temporal_history.md)；视觉特征预计算
方案见 [precomputed_resnet18_feature_training.md](precomputed_resnet18_feature_training.md)。

## 1. 一页结论

### 1.1 两个核心对比

| Experiment | 固定条件 | History model | Current Only | 结果 |
| --- | --- | ---: | ---: | --- |
| 1. SO100 Swing Apricot | merged 0807 finetune、相同 rollout protocol | H16-full：`8.4/10` | C：`4.5/10` | History `+3.9/10`；严格成功率 `70% vs 30%` |
| 2. PingTi 多果连续采摘 | 42k steps、effective batch 32、relative joint、Q25/R30 | H8-Rel：`15/22 = 68.2%` | C-Rel：`3.5/22 = 15.9%` | History `+52.3 pp` 人工归一化得分 |

两个任务的计分单位不同，`8.4/10` 和 `68.2%` 不能直接横向比较；但在各自任务内部，History
相对 Current Only 的结果方向一致。

### 1.2 两个实验分别解决了什么

- **Experiment 1 解决 History 配置问题**：camera-only visual history 已足够产生强策略；
  trainable ResNet 明显优于当前 frozen/cached 联合方案；连续 H8 与连续 H16 基本持平，而
  stride-2 版本明显更差。因此选择连续 **History8**。
- **Experiment 2 解决 action representation 问题**：相同 History8 下，absolute joint 42k
  为 `0/12`，query-relative joint 42k 为 `15/22`；固定 relative action 后，History8 又明显
  优于 Current Only。因此最终收益不能只归因于 relative action，也不能只归因于 history。
- **Close timing 的边界**：matched 42k 中反复出现“闭爪偏晚，miss 后斜上漂移”的是
  Current Only。History8 36k 曾出现 close timing 问题，但 History8 42k 没有显示它是主要
  失败模式。
- **计算代价**：History8 训练到 42k 约比 Current Only 慢 5 倍；通过 rollout 时的异步
  ResNet feature cache，真实 policy inference median 只增加 `1.78 ms`。

### 1.3 当前 recipe

```text
HPT Base
+ trainable ResNet18
+ camera-only continuous History8 TemporalMemory
+ query-anchored relative arm-joint action
+ absolute gripper target
+ async ResNet rollout cache
```

## 2. 实验主线

```text
Experiment 1: SO100 Swing Apricot

Current Only vs H16-full
        ↓  History 明显更好
只保留 camera history
        ↓  visual history 本身足以产生最佳单轮结果
H8 continuous vs H16 continuous vs H16 stride 2
        ↓  H8 ≈ H16，stride 2 明显更差
选择：camera-only continuous History8 + trainable ResNet

Experiment 2: PingTi 连续多果采摘

History8 + absolute joint
        ↓  几何布置变化后表现很差
History8 + query-relative joint
        ↓  42k: 15/22
Current Only + query-relative joint
        ↓  42k: 3.5/22
结论：relative action 很重要；固定 relative action 后，History 仍有明显收益
```

### 2.1 Experiment 1 的配置筛选摘要

| 问题 | 对比 | 观察 | 工程决定 |
| --- | --- | --- | --- |
| History 是否有用 | H16-full `8.4/10` vs C `4.5/10` | History 更好 | 保留 TemporalMemory |
| 非视觉 history 是否必需 | H16-camera-trainable 原摆位 `9.7/10` | camera-only 可达到当前最高单轮分数 | 默认只使用 visual history；不能据此断言 action/load history 无效 |
| ResNet 能否直接冻结 | cached/frozen `1.5/7` vs trainable `9.7/10` | 联合 frozen/cached 方案很差 | recipe 保留 trainable ResNet |
| History 多长 | H8 `10.3/13` vs H16 `10.2/13` | 基本持平 | 选择计算更少的 H8 |
| 能否隔帧延长覆盖 | H16-s2 `2.2/7` | 明显较差 | 保留连续近邻帧 |

### 2.2 Experiment 2 的两条消融轴

| 固定变量 | 改变变量 | 对比 | 回答的问题 |
| --- | --- | --- | --- |
| History8、数据、42k | absolute vs relative action | `0/12` vs `15/22` | Action representation 是否影响几何变化下的鲁棒性 |
| Relative action、数据、42k、Q/R | History8 vs Current Only | `15/22` vs `3.5/22` | Relative action 固定后，TemporalMemory 是否仍有贡献 |

## 3. 公共定义与证据口径

### 3.1 Current Only 与 History model

两类模型的当前输入相同：

- Top camera；
- wrist camera；
- 6D joint position（前 5 维 arm joints + gripper）；
- 6D joint load。

差别只在 temporal path：

- **Current Only**：只使用 query 时刻当前观测。
- **History8 camera-only**：TemporalMemory 接收最近 8 个连续控制点 `t-7, ..., t` 的双相机
  feature，即 16 张图像；30 Hz 下跨约 233 ms。历史 joint/load/action 不进入 TemporalMemory。
- **History16 camera-only**：接收 `t-15, ..., t`，跨约 500 ms。
- **History16 stride 2**：实际只接收 8 个点 `t-14, t-12, ..., t`，跨约 467 ms。

History8/16 都通过 2-layer cross-attention TemporalMemory 压缩为 16 memory tokens，再交给
HPT trunk 和相同的 100-step Flow Matching action head。

### 3.2 Absolute 与 query-relative joint action

Absolute joint model 直接预测 6D joint target。Query-relative model 使用：

```text
arm dims d=0..4: delta[k, d] = target_joint[k, d] - query_joint[d]
gripper dim d=5: target[k, 5] 保持绝对值
```

整个 action chunk 的 arm deltas 都以 query 时刻的同一个 joint position 为锚点，不是逐步累加。
Rollout 先用保存的 query anchor 还原绝对 joint target，再执行 joint-limit、单步变化和 gripper
safety。Relative target 在训练 transform 中即时生成，不改写原始 EgoVerse Zarr。

### 3.3 评分和限制

- Swing Apricot 使用 rollout-level `0 / 0.5 / 0.7 / 1` score：`1` 表示完成摘取并放入篮子，
  `0.7` 表示摘下但未放入，`0.5` 表示完成关键中间阶段，`0` 表示失败。
- 多果任务以单颗果实为机会数，分子允许 `0.5` 等部分分；`15/22` 是人工归一化任务得分，
  不是严格二元成功率。
- 所有实验只有一个训练 seed；物理复位、果实位置和初始摆动不能完全一致。
- 同一多果 rollout 内的多颗果实不是独立样本。
- 当前没有 validation；Lightning epoch train loss 不能替代闭环实机评估，也不应跨不同 action
  representation 直接比较绝对值。

## 4. Experiment 1：SO100 Swing Apricot

### 4.1 目标与数据

该任务的核心困难是：第一次接近会使悬挂杏子摆动，策略必须结合当前与历史视觉，隐式估计
目标运动并决定等待、重新接近或抓取。

| 数据快照 | Episodes | Frames | 30 Hz 时长 | 用途 |
| --- | ---: | ---: | ---: | --- |
| 原始 swing | 152 | 54,869 | 30.48 min | scratch 15k |
| 0807 增量 | 27 | 7,983 | 4.44 min | 增量数据 |
| merged 0807 | 179 | 62,852 | 34.92 min | finetune 与 20k 消融 |

本地 merged 目录：

```text
/home/zxwang/egoverse-zarr/so100-pick-apricot-swing-joint-load-dual-camera
```

### 4.2 History vs Current Only 主对比

| Round | Current Only | Full History16 | 结论 |
| --- | ---: | ---: | --- |
| 原始数据 scratch 15k | `1.0/7`；严格成功 `0/7` | `3.2/7`；严格成功 `0/7` | History 更常找到杏子并完成对中，但摘取/放置仍弱 |
| merged 0807 finetune 5k | `4.5/10`；严格成功 `3/10` | `8.4/10`；严格成功 `7/10` | History `+3.9` score、`+40 pp` 严格成功率 |
| 两轮描述性合并 | `5.5/17` | `11.6/17` | 两轮方向一致，但 checkpoint 和数据不同，不能视为单一 IID 实验 |

第二轮明显晃动样本中，H16-full 严格成功 `2/3`，Current Only 为 `0/2`。这是 History 对动态
目标有帮助的直接定性证据，但样本量很小。

### 4.3 History recipe 消融

| 变体 | TemporalMemory input | ResNet | Rollout 摘要 |
| --- | --- | --- | ---: |
| H16-full | camera + joint + load + executed action | trainable | `8.4/10` |
| H16-camera-cached | camera-only | frozen ImageNet + precomputed feature | `1.5/7` |
| H16-camera-trainable | camera-only | trainable | 原摆位 `9.7/10`；H8 摆位区域复测 `10.2/13` |
| H8-camera-trainable | 连续 8 点 camera-only | trainable | `10.3/13` |
| H16-s2-camera-trainable | stride-2 的 8 点 camera-only | trainable | `2.2/7` |

关键边界：

1. H16-camera-trainable 与 H16-full 的初始化/数据暴露顺序不同。因此只能说 visual history
   **足以**产生强策略，不能说历史 joint/load/action 无效或有害。
2. H16-camera-cached 同时绑定了 frozen backbone、删除在线 ColorJitter、预计算 feature 和
   不同训练路径。它证明该联合方案不可直接替代 trainable recipe，不能把全部下降只归因于 freeze。
3. H8 与 H16 在同一位置区域平均分分别为 `0.792` 和 `0.785`，非零率都是 `13/13`；没有
   证据表明连续 H16 优于 H8。
4. H16-s2 与 H8 的训练 loss 几乎重合，但 rollout 明显更差，说明隔帧可能破坏近邻运动线索，
   也再次说明 train loss 不能决定实机策略优劣。

### 4.4 泛化观察

H16-camera-trainable 在原摆位为 `9.7/10`，但更换位置后出现：

- New Position 1：`0/2`；
- New Position 2：`0/3`；
- 第三个位置也观察到策略反复朝近似固定方向移动，但没有完整计分表。

在 H8 本轮位置区域复测同一 H16 checkpoint 时，平均分降至 `0.785`。这构成强烈的
setup/distribution dependence 证据，但相机姿态、枝条形态和摆幅未被严格控制，不能把它归结
为单一的“位置过拟合”。

另有对 camera-only History16 的 10k、15k、20k checkpoint 做过人工对比：20k 的运行稳定性和成功率更高。由于没有逐次原始表，本报告只保留这一趋势，不纳入定量汇总。

### 4.5 Experiment 1 结论

Experiment 1 完成了 History recipe 的工程筛选：

```text
camera-only + continuous History8 + trainable ResNet18
```

它也留下一个未解决问题：短期视觉 history 改善动态判断，但不会自动解决训练位置覆盖不足。

## 5. Experiment 2：PingTi 连续采摘多个 Apricot

### 5.1 目标、数据与环境变化

第二个任务要求 PingTi 单臂在 90 s 内连续采摘 4--5 颗塑料杏子。数据由 12 个 LeRobot 数据集
合并转换而来：

| 项目 | 数值 |
| --- | ---: |
| Episodes | 404 |
| Frames | 581,148 |
| 30 Hz 时长 | 19,371.6 s / 322.86 min / 5.381 h |
| 图像 | Top + wrist |
| 低维观测 | 6D joint position + 6D joint load |

测试时发生了两项非刻意设计的 distribution shift：

1. Top camera 支撑杆被压弯，camera 与 arm base 的相对位置变化约数厘米；wrist camera 不变。
2. 塑料枝条被重新固定，高度、位置和形态无法精确复原。

这些变化会改变视觉到机器人关节目标的映射。它们提供了有价值的鲁棒性压力测试，但不是可
精确复现的受控 OOD benchmark。

### 5.2 训练对齐

三个模型都使用 RTX 5090、BF16、micro batch 16、gradient accumulation 2，即 effective batch
32。配置的完整目标是 `138,694` optimizer steps，使数据暴露量与 swing merged 20k 对齐：

```text
swing:  20,000 × 24 / 62,852 ≈ 7.64 passes
PingTi: 138,694 × 32 / 581,148 ≈ 7.64 passes
```

实际训练均提前停止：H8-Abs 保留到 54k、H8-Rel 到 48k、C-Rel 到 66k。用于主要对比的 42k
只相当于约 2.31 passes，但 H8-Rel 与 C-Rel 的数据暴露量完全相同。

| 模型 | History | Action | Parameters | 主要评估 checkpoint |
| --- | --- | --- | ---: | ---: |
| H8-Abs | camera-only continuous H8 | absolute joint | 46,424,646 | 42k、54k |
| H8-Rel | camera-only continuous H8 | query-relative arm + absolute gripper | 46,424,646 | 36k、42k |
| C-Rel | 无 | query-relative arm + absolute gripper | 44,309,574 | 42k |

### 5.3 Action representation 消融

固定 History8 后：

| Model/checkpoint | Rollouts | Score / opportunities | 主要观察 |
| --- | ---: | ---: | --- |
| H8-Abs 42k | 3 | `0/12` | 接近本身存在明显问题 |
| H8-Abs 54k | 4 | `1/18 = 5.6%` | 训练更久仍然很差 |
| H8-Rel 36k | 3 | `1/12 = 8.3%` | 能正确接近，但 close timing 不稳定 |
| H8-Rel 42k | 5 | `15/22 = 68.2%` | 接近、采摘和连续执行显著改善 |

旧 Current-only absolute 64-block checkpoint 在原布置下曾有约 78% 成功率，新布置下人工汇总
为 `0/15`。因为其模型规模、数据和训练路径都不同，它只能作为 absolute policy 对几何变化
敏感的背景证据，不属于受控对比。

H8-Abs 42k 与 H8-Rel 42k 没有 matched physical reset，因此仍不能隔离所有环境变化；但差距
足以支持把 query-relative joint action 纳入当前工程 recipe。

H8-Abs 30k 也做过较早期的定性 rollout，整体表现较差；由于没有完整逐次表，不纳入上表。

### 5.4 固定 relative action 后：History vs Current Only

两组使用相同数据、42k optimizer steps、effective batch 32、query-relative joint target，且
rollout 都为 30 Hz、Q25、R30、执行 25 steps、blend 5。

| 模型 | Scored rollouts | Score / opportunities | 归一化得分 |
| --- | ---: | ---: | ---: |
| H8-Rel 42k | 5 | 15/22 | **68.2%** |
| C-Rel 42k | 5 | 3.5/22 | 15.9% |
| 差值 | — | +11.5/22 | **+52.3 pp** |

Current Only 的重复失败模式是：初始接近有时正确，但 close 偏晚；miss 后逐渐斜上漂移，最终
失去目标。这个 close timing 结论属于 **C-Rel 42k**。H8-Rel 36k 曾出现同类问题，但 H8-Rel
42k 的人工记录没有显示它是主要失败模式。

另有一段 H8-Rel 42k 连续完成 4 次采摘的视频用于展示。它没有写入原始五次计分表，因此不
追加到 `15/22` 的分母。

### 5.5 训练与 rollout 计算代价

| 指标 | C-Rel 42k | H8-Rel 42k |
| --- | ---: | ---: |
| 5090 训练到 42k | 约 2 h 58 min | 约 14 h 50 min |
| 相对训练耗时 | 1× | 约 5× |
| RTX 5080 policy inference median | 33.98 ms | 35.76 ms |
| Policy inference p95 | 58.56 ms | 40.64 ms |
| Query-step loop median | 41.64 ms | 43.68 ms |
| Non-query loop median | 7.46 ms | 7.95 ms |
| History enqueue median | — | 0.017 ms |

训练变慢主要是因为一个 History8 sample 要对 8 个双相机时间点进行可反向传播的 ResNet
编码。Rollout 每个 observation 只异步编码一次并写入 feature cache，所以 inference median
只增加 `1.78 ms`。C-Rel p95 反而更高，说明这些少量实机日志含有调度 outlier；不能据此认为
History8 架构在尾延迟上更快。

### 5.6 Experiment 2 结论

Experiment 2 得到两层互相独立的工程证据：

1. 固定 History8，relative joint action 比 absolute joint action 更能承受测试几何变化。
2. 固定 relative joint action，History8 明显优于 Current Only。

因此当前结果不是“只要 relative action 就够了”，而是支持：

```text
短期视觉历史 + query-relative action
```

## 6. 跨实验结论与边界

### 6.1 可以支持的结论

1. History 相对 Current Only 的正向结果在两个机器人/任务上重复出现：SO100 swing
   `8.4/10 vs 4.5/10`，PingTi 多果 `15/22 vs 3.5/22`。
2. Experiment 1 支持连续 H8 作为当前 visual-history sweet spot；没有证据表明 H16 更好，
   而纯 stride-2 会明显伤害表现。
3. Camera-only history 足以得到强策略，但现有数据不能证明历史 action/load/proprio 没有贡献。
4. 通用 ImageNet ResNet 直接 frozen/cached 的联合方案效果差；当前 recipe 必须保留 trainable
   ResNet。Task-adapted encoder 冻结后再预计算仍是尚未完成的独立实验。
5. Experiment 2 支持 query-relative joint action 对相机/枝条几何变化下的鲁棒性很重要。
6. Async ResNet cache 将 History 的主要额外代价限制在训练阶段，部署延迟只小幅增加。

### 6.2 不能从当前数据推出的结论

- 不能把两个任务的 score 当成同一种严格成功率。
- 不能声称 History8 已经在任意 camera/branch/fruit 位置上泛化。
- 不能声称非视觉 history 无效。
- 不能把 frozen/cached 的全部下降只归因于 ResNet freeze。
- 不能把 close timing 概括成 H8-Rel 42k 的主要问题。
- 不能用未 rollout 的 H8-Rel 48k 或 C-Rel 66k 推断更长训练后的结果。
- 不能从单 seed、少量 rollout 得到论文级统计显著性结论。

## 7. 下一步优先级

1. 使用相同物理 protocol 评估 H8-Rel 48k 与 C-Rel 66k，作为 checkpoint/训练时长曲线；
   架构主对比仍保留 matched 42k。
2. 在同一个 H8-Rel 42k 上测试 `query-frequency=25/15/10`，分别记录完整成功、第一次 miss
   后恢复率、control deadline miss 和运动连续性。
3. 收集 policy 进入失败状态后的人类接管/恢复数据，而不是只增加同分布的成功示范；错误
   动作本身不作为专家标签。
4. 下地前建立 camera offset、枝条高度/深度、果实分布、光照和摆幅分层的 held-out setup，
   采用交替模型顺序和 matched reset。
5. 验证“先获得 task-adapted ResNet，再冻结同一个 encoder 并预计算 current/history
   features”的两阶段训练，降低后续 History 消融成本。
6. Protocol 稳定后，再做 `camera + executed action`、`camera + proprio`、`camera + load`
   以及“连续 H8 + 少量更早稀疏帧”的消融。

---

## Appendix A. Experiment 1 逐次 rollout

### A.1 原始数据 scratch 15k

Current Only：

| ID | Score | Note |
| ---: | ---: | --- |
| 1 | 0.5 |  |
| 2 | 0 | 杏子被碰下，没有观察到 gripper close |
| 3 | 0 | 无法将杏子置于 gripper 中间 |
| 4 | 0 | 用 gripper 下端碰掉杏子；没有稳定对中，也没有 close |
| 5 | 0.5 | 已夹住杏子，但无法摘下 |
| 6 | 0 | 无法对中；最长 450 steps/15 s |
| 7 | 0 | 无法对中；最长 450 steps/15 s |

汇总：`1.0/7`，严格成功 `0/7`，非零 `2/7`。

Full History16：

| ID | Score | Note |
| ---: | ---: | --- |
| 1 | 0.5 | 杏子位于 gripper 中间偏下，未能摘下，最终碰落 |
| 2 | 0.5 | 同上 |
| 3 | 0.5 | 同上 |
| 4 | 0.7 | 成功摘下，但没有放入篮子 |
| 5 | 0.5 | 对中但未能摘下，最终碰落 |
| 6 | 0.5 | 对中但未能摘下，最终碰落 |
| 7 | 0 | 无法对中 |

汇总：`3.2/7`，严格成功 `0/7`，非零 `6/7`。

### A.2 merged 0807 finetune 5k

Full History16：

| ID | Score | Note |
| ---: | ---: | --- |
| 1 | 1 |  |
| 2 | 1 |  |
| 3 | 0.7 | 摘下但未放入篮子 |
| 4 | 1 |  |
| 5 | 1 |  |
| 6 | 0.7 | 摘下但未放入篮子 |
| 7 | 1 |  |
| 8 | 1 | 明显晃动 |
| 9 | 0 | 明显晃动；触碰后杏子位于 gripper 右外侧 |
| 10 | 1 | 明显晃动 |

汇总：`8.4/10`，严格成功 `7/10`，非零 `9/10`。

Current Only：

| ID | Score | Note |
| ---: | ---: | --- |
| 1 | 0.5 | 已对中，但没有正确 close |
| 2 | 0.5 | 已对中，但没有正确 close |
| 3 | 0 |  |
| 4 | 1 |  |
| 5 | 1 |  |
| 6 | 0.5 | 已对中，但没有正确 close |
| 7 | 0 |  |
| 8 | 0 | 明显晃动 |
| 9 | 1 |  |
| 10 | 0 | 明显晃动；触碰后杏子位于 gripper 右外侧 |

汇总：`4.5/10`，严格成功 `3/10`，非零 `6/10`。

### A.3 Frozen/cached camera-only History16

| ID | Score | Note |
| ---: | ---: | --- |
| 1 | 1 |  |
| 2 | 0.5 | 已对中，但没有 close |
| 3 | 0 |  |
| 4 | 0 |  |
| 5 | 0 |  |
| 6 | 0 |  |
| 7 | 0 |  |

汇总：`1.5/7`，严格成功 `1/7`，非零 `2/7`。第 8 行未记录结果，不计入分母。

### A.4 Trainable camera-only History16 原摆位

| ID | Score | Note |
| ---: | ---: | --- |
| 1 | 1 |  |
| 2 | 0.7 | 摘下但未放入篮子 |
| 3 | 1 |  |
| 4 | 1 |  |
| 5 | 1 |  |
| 6 | 1 |  |
| 7 | 1 |  |
| 8 | 1 | 明显晃动；第一次未抓住，调整后成功 |
| 9 | 1 | 明显晃动；等待摆幅变小后成功 |
| 10 | 1 | 明显晃动；等待摆幅变小后成功 |

逐行复算为 `9.7/10`，严格成功 `9/10`。早期人工汇总曾写 `9.3/10`，本文采用逐行复算值。

### A.5 History 长度与 stride follow-up

H8：

| ID | Score | Note |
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

汇总：`10.3/13`，严格成功 `6/13`，非零 `13/13`。

H16 stride 2：

| ID | Score |
| ---: | ---: |
| 1 | 0.7 |
| 2 | 0 |
| 3 | 0 |
| 4 | 0 |
| 5 | 1 |
| 6 | 0.5 |
| 7 | 0 |

汇总：`2.2/7`，严格成功 `1/7`，非零 `3/7`。

H16 在 H8 摆位区域复测：

| ID | Score | Note |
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

汇总：`10.2/13`，严格成功 `5/13`，非零 `13/13`。

## Appendix B. Experiment 2 逐次 rollout

### B.1 History8 Absolute 42k / 54k

H8-Abs 42k：

| ID | Score / Total | Note |
| ---: | ---: | --- |
| 1 | 0/4 | 接近本身存在问题 |
| 2 | 0/4 | 接近本身存在问题 |
| 3 | 0/4 | 接近本身存在问题 |

H8-Abs 54k：

| ID | Score / Total |
| ---: | ---: |
| 1 | 1/4 |
| 2 | 0/3 |
| 3 | 0/5 |
| 4 | 0/6 |

### B.2 History8 Relative 36k / 42k

H8-Rel 36k：

| ID | Score / Total | Note |
| ---: | ---: | --- |
| 1 | 0/4 | 正确接近，但 close timing 不对 |
| 2 | 0/4 | 正确接近，但 close timing 不对 |
| 3 | 1/4 | 正确接近，但 close timing 不对 |

H8-Rel 42k：

| ID | Score / Total |
| ---: | ---: |
| 1 | 1.5/4 |
| 2 | 4/4 |
| 3 | 2/5 |
| 4 | 4/4 |
| 5 | 3.5/5 |

### B.3 Current Only Relative 42k

| ID | Score / Total | Note |
| ---: | ---: | --- |
| 1 | 2.5/4 |  |
| 2 | 0/4 | 斜上方小幅运动，最终失去目标 |
| 3 | 0/4 | 重新对准后 close 偏晚；多次 miss 后斜上漂移 |
| 4 | 1/5 | 首颗成功；下一颗 close timing 不对，随后斜上漂移 |
| 5 | 0/5 | 初始快速接近；close miss 后无法恢复 |

## Appendix C. 训练、loss 与 checkpoint 索引

### C.1 Experiment 1 训练汇总

| 实验 | 数据/训练 | Effective batch | 最后 epoch train loss | 耗时/状态 |
| --- | --- | ---: | ---: | --- |
| C scratch 15k | 原始数据 | 24 | 0.03094 | 约 1 h 54 min |
| H16-full scratch 15k | 原始数据 | 24 | 0.03483 | 约 21 h 56 min |
| C finetune 5k | merged，从 C 15k，LR `3e-5` | 24 | 0.02619 | 约 34 min |
| H16-full finetune 5k | merged，从 H16 15k，LR `3e-5` | 24 | 0.02753 | 约 10 h 34 min |
| H16-camera-cached 20k | merged，micro batch 24×1 | 24 | 0.03391 | 约 2 h 05 min |
| H16-camera-trainable 20k | merged，RTX 5090，8×3 | 24 | 0.02208 | 完成 |
| H8-camera-trainable 20k | merged，RTX 5090，8×3 | 24 | 0.02131 | 约 6 h 09 min |
| H16-s2-camera-trainable 20k | merged，RTX 5090，8×3 | 24 | 0.02103 | 约 6 h 16 min |

H8 与 H16 stride 2 的 epoch loss：

```text
step       2,618    5,237    7,856   10,475   13,094   15,713   18,332   19,999
H8       1.53071  0.17250  0.12904  0.08010  0.04329  0.03094  0.02405  0.02131
H16-s2   1.50053  0.17573  0.12755  0.08460  0.04366  0.03073  0.02383  0.02103
```

关键 checkpoints：

```text
# Current Only scratch 15k
logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_scratch15k_2026-07-26_15-54-32/checkpoints/step_15000.ckpt

# Full History16 scratch 15k
logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_scratch15k_2026-08-05_21-44-44/checkpoints/step_15000.ckpt

# Current Only merged finetune 5k
logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_currentonly_merged0807_from15k_finetune5k_2026-08-08_18-49-19/checkpoints/step_5000.ckpt

# Full History16 merged finetune 5k
logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_merged0807_from15k_finetune5k_2026-08-07_22-14-16/checkpoints/step_5000.ckpt

# Frozen/cached camera-only History16 20k
logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_precomputed_resnet18_scratch20k_mb24x1_2026-08-09_17-31-22/checkpoints/step_20000.ckpt

# Trainable camera-only History16 20k
logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_scratch20k_vast_2026-08-09/checkpoints/step_20000.ckpt

# Trainable camera-only History8 20k
logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history8_camera_only_scratch20k/checkpoints/step_20000.ckpt

# Trainable camera-only History16 stride 2 20k
logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_stride2_camera_only_scratch20k/checkpoints/step_20000.ckpt
```

Trainable H16 camera-only 20k 的 SHA-256：

```text
5fe83cf6dc9111b4d61aa411ab3c78fd3aa8da55cdd3ac6de045b409463cc92e
```

### C.2 Experiment 2 训练汇总

| 实验 | 最后保留/验证的 step | Epoch average train loss | 42k wall time |
| --- | ---: | --- | ---: |
| H8-Abs | 54k checkpoint；日志到 54,482 | `0.28150 @ 18,160`；`0.02390 @ 36,321`；`0.01445 @ 54,482` | 未单独记录 |
| H8-Rel | 48k | `0.30545 @ 18,160`；`0.03319 @ 36,321` | 约 14 h 50 min |
| C-Rel | 66k | `0.27546 @ 18,160`；OSS CSV 只到约 24k | 约 2 h 58 min |

本地 checkpoints：

```text
# H8 absolute
logs/pingti_hpt/hpt_fm_pingti_multi_apricot_dual_camera_base_history8_camera_only_scratch_equal_swing_epochs_mb16x2_ckpt6k/checkpoints/step_30000.ckpt
logs/pingti_hpt/hpt_fm_pingti_multi_apricot_dual_camera_base_history8_camera_only_scratch_equal_swing_epochs_mb16x2_ckpt6k/checkpoints/step_54000.ckpt

# H8 relative
logs/pingti_hpt/hpt_fm_pingti_multi_apricot_dual_camera_base_history8_camera_only_relative_joint_scratch_equal_swing_epochs_mb16x2_ckpt6k/checkpoints/step_42000.ckpt

# Current Only relative
logs/pingti_hpt/hpt_fm_pingti_multi_apricot_dual_camera_base_current_only_relative_joint_scratch_equal_swing_epochs_mb16x2_ckpt6k/checkpoints/step_42000.ckpt
logs/pingti_hpt/hpt_fm_pingti_multi_apricot_dual_camera_base_current_only_relative_joint_scratch_equal_swing_epochs_mb16x2_ckpt6k/checkpoints/step_66000.ckpt
```

OSS 保存 H8-Abs 到 54k、H8-Rel 到 48k 的 6k 间隔 checkpoints。C-Rel 的 OSS checkpoint
同步只到 18k；42k/66k 在退租前直接 SCP 到本机。Checkpoint 元数据已验证：H8-Rel 42k、
C-Rel 42k、C-Rel 66k 和 H8-Abs 54k 的 `global_step` 分别为 42k、42k、66k、54k。

相关训练入口：

- H8-Abs：[`memoryhpt_pingti_multi_apricot_history8_equal_epochs.supervisor.conf`](../deploy/vast/memoryhpt_pingti_multi_apricot_history8_equal_epochs.supervisor.conf)
- H8-Rel：[`train_zarr_pingti_right_arm_joint_load_dual_camera_history8_camera_only_relative_joint_equal_swing_epochs.yaml`](../egomimic/hydra_configs/train_zarr_pingti_right_arm_joint_load_dual_camera_history8_camera_only_relative_joint_equal_swing_epochs.yaml)
- C-Rel：[`train_zarr_pingti_right_arm_joint_load_dual_camera_current_only_relative_joint_equal_swing_epochs.yaml`](../egomimic/hydra_configs/train_zarr_pingti_right_arm_joint_load_dual_camera_current_only_relative_joint_equal_swing_epochs.yaml)

## Appendix D. Experiment 2 数据来源与 rollout 参数

### D.1 12 个 LeRobot 数据源

```text
/home/zxwang/.cache/huggingface/lerobot/zhenxuan/pingti-single-arm-pick-apricot-0628
/home/zxwang/.cache/huggingface/lerobot/zhenxuan/pingti-single-arm-pick-apricot-0629
/home/zxwang/.cache/huggingface/lerobot/zhenxuan/pingti-single-arm-pick-apricot-0630
/home/zxwang/.cache/huggingface/lerobot/zhenxuan/pingti-single-arm-pick-apricot-0701
/home/zxwang/.cache/huggingface/lerobot/zhenxuan/pingti-single-arm-pick-apricot-0702
/home/zxwang/.cache/huggingface/lerobot/zhenxuan/pingti-single-arm-pick-apricot-0703
/home/zxwang/.cache/huggingface/lerobot/zhenxuan/pingti-single-arm-pick-apricot-0704
/home/zxwang/.cache/huggingface/lerobot/zhenxuan/pingti-single-arm-pick-apricot-0705
/home/zxwang/.cache/huggingface/lerobot/zhenxuan/pingti-single-arm-pick-apricot-0705-2
/home/zxwang/.cache/huggingface/lerobot/zhenxuan/pingti-single-arm-pick-apricot-0706
/home/zxwang/.cache/huggingface/lerobot/zhenxuan/pingti-single-arm-pick-apricot-0708
/home/zxwang/.cache/huggingface/lerobot/zhenxuan/pingti-single-arm-pick-apricot-0711-3
```

Vast 转换入口：

- [`download_pingti_multi_apricot_dataset.sh`](../deploy/vast/download_pingti_multi_apricot_dataset.sh)
- [`prepare_pingti_multi_apricot_dataset.sh`](../deploy/vast/prepare_pingti_multi_apricot_dataset.sh)

```text
# Raw LeRobot archives
oss://egovideozxwang/lerobot-datasets/zhenxuan/pingti-single-arm-pick-apricot-multi-0628-0711/raw-v1

# Vast EgoVerse Zarr symlink union
/workspace/datasets/pingti-multi-apricot/egoverse-zarr
```

### D.2 Matched 42k rollout 参数

真实日志记录的公共配置：

```text
robot: PingTi follower
frequency: 30 Hz
query-frequency: 25
resampled-action-len: 30
executed steps per query: 25
rollout-blend-steps: 5
action-start-index: 0
max-steps: 2700 (90 s)
image: 640x480 MJPG @ 30 fps
Top camera: /dev/video2, rotate 180 degrees
Wrist camera: /dev/video0, no rotation
History8 action history: disabled
```

Camera device index 是当时主机的枚举结果，复现实验时必须重新确认。H8 使用
`pingti_hpt_joint_receding_rollout_async_resnet.py`；Current Only 使用同步 rollout 脚本。
Async queue size 8 是 worker queue 容量，不代表 History 长度；History horizon 从 checkpoint
配置读取。
