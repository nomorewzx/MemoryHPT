# History8 HPT Base 中等规模 optional-target 实验结果

## 1. 结论

这轮实验使用同一帧中真实存在的另一颗 Apricot 作为 counter-factual target B，未使用平移、
缩放或随机生成的 `wrong bbox`。

结果支持两个不同强度的结论：

1. **Target condition 已进入策略计算，且会产生方向大体正确的微弱响应。** 将 condition
   从示范目标 A 换为真实目标 B 后，五个 checkpoint 的平均 decoded switch cosine 为
   `0.429--0.599`，79.1%--86.0% 的 clip 在 B 方向上有正投影。
2. **当前响应远不足以构成可靠的 target commitment。** 沿 A→B 方向的位移投影仅为完整
   目标间距的 `0.013%--0.030%`；B-conditioned 轨迹只有 10.9%--12.4% 的 clip 比 A 更接近
   B；A condition 对示范动作的 MSE 也没有显著优于 B condition。

因此，中等规模实验排除了“bbox 完全没有进入网络”的失败模式，但没有证明“换 target 后
policy 会切换到另一颗果”。现在不建议直接扩到 414 episodes 或进入真机 target-conditioned
rollout。应先增强 instance-level supervision，再重复同一套离线门槛。

## 2. 数据与严格 counter-factual 集合

固定、episode-disjoint 切分：

| Split | Episodes | Frames | Target-valid frames | 用途 |
|---|---:|---:|---:|---|
| train13 | 13 | 20,269 | 7,799 | 300/1k 小规模训练与方向 probe 校准 |
| train52 | 52 | 77,083 | 29,790 | 1k/2k/3k 中等规模训练 |
| valid26 | 26 | 35,483 | 13,155 | 所有 checkpoint 的共同验证集 |

A 是人工审核后由 SAM2 传播的示范目标；B 是同一帧中的另一颗 YOLO-world Apricot candidate。
B 还必须满足低 A/B IoU、足够中心距离、至少 0.5 s 的短时关联稳定、画面边界约束。严格
筛选后：

| Split | A/B clips | Sampled frames |
|---|---:|---:|
| train13 | 31 | 266 |
| train52 | 116 | 928 |
| valid26 | 43 | 325 |

所有 valid26 contact sheets 已逐页目检，A 和 B 均为真实、可区分的两颗 Apricot。评估从
每个 valid clip 取 3 帧，共 43 clips / 129 frames。

## 3. 实验设置

- 模型：History8 HPT Base，`embed_dim=256`、16 blocks、history horizon 8；未使用 Tiny HPT。
- 初始化：同一个原始 History8 HPT Base `step_42000.ckpt`。
- target token：`[valid, cx, cy, w, h, age, vx, vy, vw, vh]`，25% condition dropout。
- 图像 backbone 冻结；optimizer LR `2e-5`；bf16；RTX 5080 Laptop 16 GB。
- 13ep/1k 和 52ep/3k 均从原始 Base 独立初始化，避免串行 fine-tune 混淆数据规模效应。
- A/B/off 三次推理使用完全相同的图像、history、关节状态和 flow-matching seed，只替换
  target token。

训练产物：

- `logs/pingti_hpt/hpt_fm_pingti_target_condition_base_history8_train13_1k_fixedvalid26/`
- `logs/pingti_hpt/hpt_fm_pingti_target_condition_base_history8_train52_3k_fixedvalid26/`

## 4. 方向代理的有效性

非真机 counter-factual 没有 B intervention 后的真实未来轨迹。评估先在 train13 的真实示范
上拟合一个 ridge probe：

```text
SO101 FK motion in current gripper frame -> target center relative to grasp point
```

再只在 valid26 上验证。所有 checkpoint 共用同一 probe，避免比较时改变标尺。

| Held-out metric | Value |
|---|---:|
| Samples | 129 |
| Mean nontrivial cosine | 0.9119 |
| Positive cosine fraction | 98.37% |
| X sign accuracy | 60.47% |
| Y sign accuracy | 94.57% |
| R² | 0.3056 |

因此 probe 适合判断粗方向，但不适合声称精确像素位移；下文把 projection 只作为相对响应幅度。

## 5. 共同 valid26 上的结果

`projection` 是 decoded action switch 在 A→B 方向上的投影，除以真实 A/B 中心距离；例如
`0.00030` 代表约 0.030% 的完整 A→B 位移。`off advantage` 为
`base MSE - optional-target-off MSE`，正数表示 target-off 不差于原始 Base。

| Checkpoint | A action MSE | A→B action MAE | Projection | Switch cosine | Positive projection | A beats B | B closer than A | Off advantage | Off win rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 13ep / 300 | 1.9564 | 0.004131 | 0.000170 | 0.461 | 86.05% | 58.14% | 11.63% | -0.0880 | 44.53% |
| 13ep / 1k | 1.8376 | 0.003821 | 0.000134 | 0.429 | 79.07% | 60.47% | 12.40% | -0.1255 | 49.22% |
| 52ep / 1k | 2.1295 | 0.003572 | 0.000298 | 0.599 | 86.05% | 58.14% | 12.40% | -0.5639 | 39.06% |
| 52ep / 2k | 1.8603 | 0.003657 | 0.000238 | 0.499 | 86.05% | 58.14% | 11.63% | +0.0680 | 50.78% |
| 52ep / 3k | 1.9176 | 0.003579 | 0.000220 | 0.477 | 86.05% | 55.81% | 10.85% | +0.0557 | 53.12% |

关键 95% CI：

| Checkpoint | Projection 95% CI | Switch cosine 95% CI | A-over-B MSE advantage 95% CI | Off advantage 95% CI |
|---|---:|---:|---:|---:|
| 13ep / 300 | `[0.000073, 0.000267]` | `[0.327, 0.596]` | `[-0.000780, 0.002623]` | `[-0.3206, 0.1446]` |
| 13ep / 1k | `[0.000053, 0.000215]` | `[0.299, 0.559]` | `[-0.000935, 0.002204]` | `[-0.4092, 0.1583]` |
| 52ep / 1k | `[0.000215, 0.000380]` | `[0.475, 0.723]` | `[-0.000989, 0.002578]` | `[-0.9452, -0.1826]` |
| 52ep / 2k | `[0.000135, 0.000340]` | `[0.366, 0.632]` | `[-0.001385, 0.001445]` | `[-0.1819, 0.3178]` |
| 52ep / 3k | `[0.000113, 0.000328]` | `[0.343, 0.611]` | `[-0.001207, 0.001861]` | `[-0.2635, 0.3750]` |

## 6. 如何解释数据规模和训练步数

### 6.1 增加 episodes 有一个可重复的弱正效应

在同为 1k steps 时，13→52 episodes 将 projection 从 `0.000134` 提高到 `0.000298`，
cosine 从 `0.429` 提高到 `0.599`。这说明更多多果视角确实帮助网络学到“B 在哪一边”。

但 52ep/1k 的 target-off 明显退化：off advantage 为 `-0.5639`，95% CI 全部小于 0。
因此它不能作为 rollout checkpoint。

### 6.2 增加 steps 修复 optional/off，但没有继续增强 target commitment

在固定 52 episodes 时，1k→2k→3k：

- target-off 从显著差于 Base 恢复到与 Base 无显著差异；
- A action MSE 在 2k 最低；
- A→B projection 和 cosine 反而逐步下降；
- A condition 从未显著优于 B condition，所有 A-over-B MSE advantage CI 都跨 0。

这不是单调的 target-learning 曲线。最合理的解释是：普通行为克隆可以借助图像/history 直接
预测示范动作，随着训练继续，网络更擅长这条捷径，但没有被目标函数强制区分同帧的 A 和 B。
25% condition dropout 还会进一步鼓励无 condition 也能完成预测。

### 6.3 当前最合适的 checkpoint

若必须选一个离线候选，52ep/2k 是当前较平衡的点：action MSE 最低、direction response
仍显著为正、target-off 与原始 Base 无显著差异。但它仍不满足实例切换门槛，不能据此声称
已具备可靠 target commitment。

## 7. 下一轮最小实验

在 414-episode 全量训练或真机前，建议先保留相同 52/26 split，只改变 supervision：

1. 将 condition dropout 从 25% 降到 10%，其余全部保持不变；
2. 对多果帧构造 A/B paired batch；A 走示范 BC loss，B 增加 instance-ranking / direction
   consistency loss，直接惩罚 A/B action 完全相同；
3. 对 multi-fruit target-valid 帧做 hard-sample oversampling，而不是只平衡 target-on/off；
4. checkpoint 选择首先看 A-over-B advantage 和 normalized projection，再看普通 validation loss。

进入真机前仍建议要求：A-over-B 95% CI 下界大于 0、A beats B >65%、B-conditioned decoded
motion 至少在多数 clip 上更接近 B，并且 target-off 相对 Base 不显著退化。

## 8. 结果文件

- 13ep/300：`logs/pingti_hpt/hpt_fm_pingti_target_condition_base_history8_offline_small_13ep_300_posencfix/real_apricot_counterfactual_fixedvalid26.md`
- 13ep/1k：`logs/pingti_hpt/hpt_fm_pingti_target_condition_base_history8_train13_1k_fixedvalid26/real_apricot_counterfactual_fixedvalid26.md`
- 52ep/1k：`logs/pingti_hpt/hpt_fm_pingti_target_condition_base_history8_train52_3k_fixedvalid26/real_apricot_counterfactual_step1000_fixedvalid26_common_train13_probe.md`
- 52ep/2k：`logs/pingti_hpt/hpt_fm_pingti_target_condition_base_history8_train52_3k_fixedvalid26/real_apricot_counterfactual_step2000_fixedvalid26_common_train13_probe.md`
- 52ep/3k：`logs/pingti_hpt/hpt_fm_pingti_target_condition_base_history8_train52_3k_fixedvalid26/real_apricot_counterfactual_fixedvalid26_common_train13_probe.md`

每个 Markdown 旁边都有同名 JSON，包含 per-sample 结果和全部置信区间。
