# Apricot Target Annotation App 设计

## 1. 文档状态

- 状态：Design Proposal v1
- 目标数据：PingTi multi-apricot LeRobot v3 数据集
- 数据规模：12 个数据源、404 个长 episode、581,148 帧、30 Hz、top/right 双相机
- 目标模型：target-conditioned MemoryHPT（以单颗 apricot 的 bbox 为空间条件）

## 2. 决策摘要

第一版采用本地单用户 Web App，而不是改造通用标注平台：

- Python/FastAPI 提供数据、帧和标注 API；
- 浏览器 Canvas 提供逐帧播放、点击、bbox/mask overlay 和时间轴编辑；
- 独立 GPU worker 常驻 SAM2.1 Hiera Base+；
- SQLite/WAL 保存可编辑工作状态；
- JSONL/Parquet/NPZ 作为不可变、可版本化的训练 sidecar；
- 原始 LeRobot 和转换后的 Zarr 始终只读；
- 一个 annotation job 对应一个单果实采摘周期，而不是一个长 episode。

App 只回答“这一轮动作摘的是哪一颗”。成熟度检测数据的全实例 bbox、mask 和成熟度等级不属于第一版范围。

## 3. 目标与非目标

### 3.1 目标

1. 从长 episode 中半自动产生单果实采摘周期。
2. 标注员每个周期只需点选一次实际被摘的目标果实。
3. SAM2 将目标 mask/bbox 向前、向后传播到有效区间。
4. 支持快速回放、补点纠错、周期边界修正和审核。
5. 生成与原始帧严格对齐、可恢复、可审计的 target sidecar。
6. 导出数据能够阻止 action chunk 跨入下一次采摘。

### 3.2 非目标

- 不在第一版中标注画面里的所有 apricot。
- 不标注成熟度等级，也不训练 maturity detector。
- 不让标注 App 直接修改或复制约 90 GB 原始视觉数据。
- 不在第一版中建设账号、权限、云存储或多人实时协作。
- 不把 SAM2 自动结果直接视为 ground truth；接受动作必须由人完成。

## 4. 核心标注语义

### 4.1 原子任务

一个 job 对应一次完整的：

```text
cycle_start -> approach -> pre_contact -> grasp -> lift/transport -> release -> cycle_end
```

- `cycle_start`：上一颗释放并稳定后，开始前往当前目标。
- `anchor_frame`：目标仍清晰可见、通常位于抓取前 0.5--1.5 秒的人工点选帧。
- `grasp_frame`：夹爪持续闭合并出现持物证据的时刻。
- `release_frame`：夹爪打开并释放当前果实的时刻。
- `cycle_end`：release 后 10--15 帧，用于保留稳定结束状态。

### 4.2 目标状态

| 区间 | target_active | target_visible | target_locked | bbox |
|---|---:|---:|---:|---|
| cycle_start 到 grasp 前 | 1 | 1（可见时） | 0 | SAM2 当前 bbox |
| 短暂遮挡 | 1 | 0 | 0 | last-valid bbox |
| grasp 到 release | 1 | 0 | 1 | last-valid pre-grasp bbox |
| release 之后 | 0 | 0 | 0 | 全 0 |

`target_visible` 与 `target_active` 必须分开：抓住以后目标通常不再需要 detector 持续观察，但当前 pick-and-place 技能仍未完成。

### 4.3 单目标原则

同一帧可以出现多颗 apricot，但一个 job 只能有一个 `target_track_id`。如果一个候选周期包含两次抓取、换目标或失败后重新尝试，必须拆分或标为异常，不能静默合并。

## 5. 用户角色

### 5.1 Annotator

- 审核周期边界；
- 点击实际目标；
- 检查传播结果并补点；
- 接受、跳过或标记异常。

### 5.2 Reviewer

- 复核全部自动异常；
- 抽查 10%--20% 普通 accepted job；
- 将错误 job 退回 `needs_correction`。

### 5.3 Dataset Engineer

- 生成候选周期；
- 管理数据版本和 checkpoint hash；
- 执行导出、校验与训练 round-trip。

## 6. 主工作流

```mermaid
flowchart LR
    A["LeRobot v3 只读数据"] --> B["事件检测与候选周期"]
    B --> C["人工检查边界"]
    C --> D["抓取前点选目标"]
    D --> E["SAM2 双向传播"]
    E --> F{"快速回放是否正确"}
    F -- 否 --> G["错误帧补点或框"]
    G --> E
    F -- 是 --> H["接受并冻结 revision"]
    H --> I["QC 与 sidecar 导出"]
    I --> J["MemoryHPT dataset reader"]
```

### 6.1 自动预处理

预处理器读取 LeRobot parquet 中的 action/state，并创建候选事件：

1. 对 gripper action 做平滑，检测持续 close/open 转换；
2. 使用 gripper load、手臂位移和最小持续时间过滤抖动；
3. 以相邻 release 为周期边界候选；
4. 为 top/right 视频建立 `(dataset, episode, frame) -> (video file, timestamp)` 索引；
5. 给每个 job 计算自动建议的 `anchor_frame`；
6. 置信度不足的 job 初始状态设为 `boundary_review`。

自动检测只负责缩短人工搜索，不负责最终语义判定。

### 6.2 人工点选与传播

1. 打开 job 时，默认定位到 `anchor_frame`。
2. 标注员播放前后片段，根据后续抓取结果确定目标身份。
3. 在 top camera 上单击目标中心；必要时改用 box prompt。
4. GPU worker 先返回当前帧 mask，再并行执行：
   - anchor -> grasp 的正向传播；
   - anchor -> cycle_start 的反向传播。
5. grasp 之后不继续要求 mask 精确跟随，而是按状态语义生成训练字段。

### 6.3 检查与纠错

- 默认以 2x 或 4x 速度播放 overlay。
- 绿色表示人工确认，琥珀色表示尚未确认的传播，红色表示 QC 异常。
- 发生 ID switch、mask 黏到夹爪或 bbox 跳变时，在首个错误帧增加 positive/negative point 或 box prompt。
- 新 prompt 创建新 revision；旧 revision 不覆盖，保留审计记录。

## 7. UI 设计

### 7.1 桌面布局

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ Dataset / Episode / Cycle     Progress     Model/GPU status     Save state │
├──────────────┬───────────────────────────────────────┬─────────────────────┤
│ Job queue    │ Top camera（主画布）                  │ Current job         │
│              │ mask / bbox / click prompts           │ phase boundaries    │
│ Accepted     ├───────────────────┬───────────────────┤ prompt tools        │
│ Needs review│ Wrist camera      │ zoom / crop        │ propagate / accept  │
│ Flagged      │（只读辅助判断）   │                   │ skip / flag         │
├──────────────┴───────────────────┴───────────────────┴─────────────────────┤
│ Frame timeline + phase bands + gripper action + gripper load              │
│ cycle_start       anchor       grasp                 release     cycle_end │
├────────────────────────────────────────────────────────────────────────────┤
│ Previous/Next frame   Play   Speed   Jump to anchor/grasp   Revision       │
└────────────────────────────────────────────────────────────────────────────┘
```

主画布优先级高于队列和指标；腕部画面用于确认接触/夹持，不接收目标 prompt。

### 7.2 UI 状态机

```mermaid
stateDiagram-v2
    [*] --> candidate
    candidate --> boundary_review
    boundary_review --> target_selection: 边界确认
    target_selection --> propagating: 点选或画框
    propagating --> needs_review: 传播完成
    propagating --> propagation_failed: 异常
    propagation_failed --> target_selection: 重试/换模型
    needs_review --> propagating: 补点或改框
    needs_review --> accepted: 人工接受
    needs_review --> skipped: 无效/无法判断
    accepted --> needs_correction: Reviewer 退回
    needs_correction --> propagating: 修正 prompt
```

边界修改、目标 prompt 修改或 source manifest 改变，都必须让已有传播结果失效，不能沿用陈旧结果。

### 7.3 主交互

| 操作 | 鼠标/UI | 快捷键建议 |
|---|---|---|
| 前/后 1 帧 | 时间轴按钮 | `A` / `D` |
| 前/后 10 帧 | 时间轴按钮 | `Shift+A` / `Shift+D` |
| 播放/暂停 | 播放按钮 | `Space` |
| 跳到 anchor | phase marker | `1` |
| 跳到 grasp | phase marker | `2` |
| positive point | 点击主画布 | `P` |
| negative point | 点击主画布 | `N` |
| box prompt | 拖拽主画布 | `B` |
| 传播 | 右侧主按钮 | `Enter` |
| 接受 | 右侧主按钮 | `Ctrl+Enter` |
| 标记异常 | 右侧按钮 | `F` |
| 下一 job | 队列/导航 | `J` |

快捷键在文本输入聚焦时必须禁用，防止误接受。

### 7.4 防错设计

- 没有人工 prompt 时禁用“接受”。
- 修改边界后禁用“接受”，直到重新传播。
- `target_track_id` 在一个 job 中不可变；更换目标会创建新 revision。
- 接受前自动播放 anchor 前后和首个 QC 异常附近帧。
- 跳过必须选择原因：`no_pick`、`multi_pick`、`target_not_visible`、`bad_video`、`bad_cycle`、`other`。
- 不提供成熟度下拉框，避免把两个标注任务混合。

## 8. 系统架构

```mermaid
flowchart TB
    UI["Browser UI\nCanvas + Timeline"] --> API["FastAPI App Server"]
    API --> IDX["Dataset Index / Frame Service"]
    API --> DB["SQLite WAL\nJobs + Revisions + Audit"]
    API --> Q["Local GPU Job Queue"]
    Q --> SAM["SAM2 Worker\nModel resident on RTX 5080"]
    SAM --> CACHE["Derived Mask Cache"]
    IDX --> RAW["Read-only LeRobot Videos + Parquet"]
    DB --> EXP["Versioned Exporter"]
    CACHE --> EXP
    EXP --> SIDE["JSONL/Parquet/NPZ Sidecar"]
    SIDE --> HPT["MemoryHPT Dataset Adapter"]
```

### 8.1 进程边界

#### App server

- 服务静态前端和 REST API；
- 校验状态转换；
- 负责 autosave、revision 和审计；
- 不直接持有 CUDA context。

#### Frame service

- 解析 LeRobot v3 video index；
- 使用 PyAV/FFmpeg 定位 top/right 帧；
- 返回适合浏览器显示的 JPEG；
- LRU 缓存当前 job 周围帧；
- 激活 job 时预取 anchor 前后帧。

#### SAM2 worker

- 单独进程，Base+ checkpoint 常驻显存；
- 接收 `job_id + revision + prompts + range`；
- 结果写临时目录，完成后 atomic rename；
- 返回逐帧 mask RLE、bbox、object score 和运行元数据；
- 新 revision 到达时取消或丢弃旧 revision 的迟到结果。

#### Exporter

- 从 accepted revision 生成只读 sidecar；
- 验证源数据 hash、帧数、边界与数组 shape；
- 生成 manifest 和 QC summary；
- 不依赖正在运行的 App server。

### 8.2 为什么工作库使用 SQLite、训练导出使用文件

JSONL 不适合作为频繁修改、撤销和并发 autosave 的工作数据库。SQLite/WAL 提供事务与崩溃恢复；训练阶段则更适合不可变、可 hash 的 Parquet/NPZ sidecar。二者职责分离：

- SQLite 是可编辑 annotation workspace；
- sidecar export 是可复现 dataset artifact。

第一版只允许一个 App server 打开 workspace，并用 lock file 防止重复启动。

## 9. 数据模型

### 9.1 Job

```json
{
  "job_id": "0628-ep000012-pick03",
  "source_dataset": "pingti-single-arm-pick-apricot-0628",
  "episode_index": 12,
  "cycle_index": 3,
  "cycle_start": 820,
  "anchor_frame": 945,
  "grasp_frame": 977,
  "release_frame": 1198,
  "cycle_end": 1210,
  "status": "needs_review",
  "active_revision": 4
}
```

所有 frame index 都是 episode-local、零起始、闭区间语义；API 和导出层不得混用全局索引。

### 9.2 Prompt revision

```json
{
  "job_id": "0628-ep000012-pick03",
  "revision": 4,
  "target_track_id": 1,
  "prompts": [
    {"frame": 945, "type": "positive_point", "x": 0.412, "y": 0.337},
    {"frame": 932, "type": "negative_point", "x": 0.451, "y": 0.351}
  ],
  "sam_model": "sam2.1_hiera_base_plus",
  "checkpoint_sha256": "...",
  "created_by": "annotator",
  "created_at": "ISO-8601"
}
```

坐标统一保存为相对于原始 640x480 图像的 `[0, 1]` 浮点数，UI 缩放不影响标注。

### 9.3 导出布局

```text
apricot_target_v1/
├── manifest.json
├── cycles.parquet
├── audit.jsonl
├── episodes/
│   ├── 0628_episode_000012.npz
│   └── ...
├── masks/                    # 可选，压缩 RLE
│   ├── 0628-ep000012-pick03.json.zst
│   └── ...
└── qc/
    ├── summary.json
    └── flagged_jobs.jsonl
```

每个 episode NPZ：

| 字段 | dtype/shape | 说明 |
|---|---|---|
| `target_bbox_top` | `float32 [T,4]` | normalized `cx,cy,w,h` |
| `target_visible` | `uint8 [T]` | 当前帧目标是否可见 |
| `target_active` | `uint8 [T]` | 当前原子任务是否仍在执行 |
| `target_locked` | `uint8 [T]` | 是否已经抓住目标 |
| `pick_cycle_id` | `int32 [T]` | 非周期帧为 `-1` |
| `phase_id` | `uint8 [T]` | 统一 phase enum |
| `annotation_confidence` | `float32 [T]` | 人工/传播/QC 综合置信度 |
| `annotation_valid` | `uint8 [T]` | 训练是否允许采样 |

`manifest.json` 必须包含：source info.json hash、source episode metadata hash、App git commit、SAM2 checkpoint hash、export schema version、accepted job 列表 hash。

## 10. API 草案

| Method | Path | 用途 |
|---|---|---|
| `GET` | `/api/jobs/next` | 获取下一候选 job |
| `GET` | `/api/jobs/{id}` | job、边界、revision 和 QC |
| `GET` | `/api/jobs/{id}/frame/{frame}` | 返回 top/right 帧 |
| `PATCH` | `/api/jobs/{id}/boundaries` | 原子更新边界并使旧传播失效 |
| `POST` | `/api/jobs/{id}/prompts` | 创建新 prompt revision |
| `POST` | `/api/jobs/{id}/propagations` | 提交 GPU 传播任务 |
| `GET` | `/api/propagations/{run_id}` | 查询进度/错误 |
| `GET` | `/api/jobs/{id}/overlay/{frame}` | mask/bbox overlay 数据 |
| `POST` | `/api/jobs/{id}/accept` | 接受指定 revision |
| `POST` | `/api/jobs/{id}/skip` | 带原因跳过 |
| `POST` | `/api/jobs/{id}/flag` | 标记 reviewer 问题 |

API 写操作都带 `expected_revision`，冲突返回 409，防止迟到请求覆盖新状态。

## 11. 自动 QC

### 11.1 几何异常

- bbox 中心单帧跳变超过图像对角线的 15%；
- bbox 面积相邻帧比例超过 2.0；
- bbox 超出图像或宽高非正；
- grasp 前连续不可见超过可配置阈值；
- mask 与 bbox 不一致；
- mask 突然主要覆盖夹爪区域。

阈值只用于排序和标红，不自动删除标注。

### 11.2 周期异常

- `cycle_start < anchor <= grasp < release <= cycle_end` 不成立；
- 一个 frame 被两个 accepted cycle 同时设为 active；
- 一个周期没有人工 prompt；
- action chunk 有可能跨越下一个 cycle；
- source episode 帧数与 sidecar 长度不一致；
- accepted revision 的 propagation run 不完整。

### 11.3 人工复核策略

- 100% 复核所有自动 flagged job；
- 100% 复核 `multi_pick`、`target_not_visible`；
- 随机复核 10%--20% 普通 accepted job；
- 按 annotator、日期和数据源分层抽样，避免只抽到简单场景。

## 12. 训练接入约束

1. Dataset reader 只从 accepted + valid 帧采样。
2. 训练样本使用当前 top feature 上的 bbox ROI/geometry token；第一版 target condition 不增加历史 bbox token。
3. H8 视觉历史可以跨 `cycle_start` 向前 padding，但不得携带上一颗的 active target condition。
4. action chunk 到 `cycle_end` 必须截断并以 hold action padding：relative arm delta 为 0，gripper 保持结束状态。
5. 不允许用“将 A 的 bbox 换成 B、动作仍摘 A”的伪反事实增强。
6. Oracle bbox 阶段通过后才能引入 detector box、同目标 jitter 和短暂丢失增强。

## 13. 性能目标

在 RTX 5080 Laptop 上的产品目标：

- App 启动后 SAM2 checkpoint 只加载一次；
- cached frame seek p95 < 150 ms；
- uncached frame seek p95 < 500 ms；
- 当前帧 prompt mask 在模型热身后目标 < 1 s；
- 300 帧 Base+ 双向传播目标 < 15 s；
- autosave < 100 ms，崩溃后最多丢失一个未完成鼠标操作；
- UI 在传播时保持可用，允许切到下一 job。

实际 SLA 必须由 300/600/1200 帧 benchmark 校准，不能直接把官方 A100 FPS 当作验收值。

## 14. 部署与安全

- 默认仅监听 `127.0.0.1`；
- source roots 通过配置文件白名单声明，API 不接受任意文件路径；
- 原始数据目录以只读方式打开；
- SAM2 独立环境，避免破坏 MemoryHPT 训练环境；
- workspace、cache、export 分目录；
- 每次 export 写入临时目录，通过校验后 atomic rename；
- workspace 每日备份 SQLite 和 manifest，不复制可重新生成的 frame cache。

## 15. 测试策略

### 15.1 单元测试

- gripper event detection；
- episode/video/frame 索引映射；
- 坐标归一化和 Canvas 反变换；
- job 状态转换和 revision 冲突；
- bbox/mask QC；
- cycle clipping 和 action padding。

### 15.2 集成测试

- 一个 300 帧 golden clip：点击、传播、补点、接受、导出；
- server 或 worker 在传播中途崩溃后的恢复；
- 修改边界后旧结果失效；
- 导出后重新读取并逐帧与源视频 overlay 对齐；
- 同一 source manifest 重复导出产生相同 artifact hash。

### 15.3 训练 round-trip

- 从 sidecar 采样一个 batch；
- 检查 bbox 与 resize/crop 后图像严格对齐；
- 检查最后一个 action chunk 不包含下一颗果实动作；
- 跑短训练确保新字段、checkpoint non-strict load 和 rollout adapter 均可用。

## 16. 分阶段实现

### Phase 0：10 个 episode 的 vertical slice

- 数据索引和自动候选周期；
- top/right 同步帧浏览；
- 边界编辑；
- 单点 prompt；
- SAM2 当前帧 mask + 双向传播；
- SQLite autosave；
- 最小 NPZ export。

完成标准：从原始 LeRobot 到 MemoryHPT batch 的端到端 round-trip 成功。

### Phase 1：可持续标注

- 快捷键、预取和 GPU 后台队列；
- positive/negative/box correction；
- overlay 高速回放；
- resume、skip reasons、revision history；
- 50--100 个 episode 的实际标注试运行。

### Phase 2：QC 与全量生产

- 自动 QC、review queue、抽样审核；
- versioned export 和 manifest hash；
- 全 404 episode 标注；
- 统计人时、传播失败率和每 job correction 次数。

### Phase 3：策略闭环

- 从 H8-Rel 42k 进行 Oracle-BBox 微调；
- 同场景 bbox A/B/C matched-reset rollout；
- 若 policy 忽略 bbox，暂停全量扩标并补录随机指定目标遥操作数据。

## 17. 第一版验收条件

1. 标注员完成一个正常 job 的中位人工操作不超过 30 秒。
2. 关闭并重新打开 App 后能恢复到最后一个已保存 revision。
3. 任何 accepted job 都能追溯到 source frame、人工 prompt、SAM2 checkpoint 和 reviewer。
4. 原始 LeRobot/Zarr 文件 hash 在整个流程前后不变。
5. 导出的 dense 数组与 episode 帧数完全一致。
6. 训练采样不会跨越下一个 target cycle。
7. 10 个 golden job 中不得出现静默 target ID switch。

## 18. 后续独立扩展：成熟度标注

成熟度 App 可以复用 frame viewer、Canvas、revision、review 和 export 基础设施，但其 job/label 语义不同：

- 一帧需要标出所有可见 apricot；
- 每个 instance 有独立 bbox/mask、成熟度分布和置信度；
- 数据 split 按 fruit/day/tree，而不是随机 frame；
- 不与本 App 的 `target_track_id` 混成同一张标签表。

推理时两条链路才汇合：maturity detector 输出全部实例，selector 选一个实例，tracker 锁定它，MemoryHPT 接收单个 bbox。
