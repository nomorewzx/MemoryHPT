# MemoryHPT：Vast.ai + Aliyun OSS 训练运维手册

本文记录从一台新的 Vast.ai GPU 实例开始，部署私有 MemoryHPT 代码、安装 RTX 5090 训练环境、同步 Aliyun OSS RAM 凭证、下载并解压 EgoVerse Zarr 数据、通过 Supervisor 启动训练，以及持续回传 checkpoint 和日志的完整流程。

本文中的命令不会包含真实 AccessKey。不要把 `.ossutilconfig`、STS token、GitHub 私钥或带签名参数的 URL 提交到仓库或粘贴进公开日志。

## 1. 本次已验证的配置

### 服务器与运行时

- GPU：NVIDIA RTX 5090 31.8 GiB（SM 12.0 / Blackwell）
- Python：3.12
- 虚拟环境：`/venv/main`
- PyTorch：2.10.0 + CUDA 12.8
- torchvision：0.25.0 + CUDA 12.8
- Lightning：2.6.1
- Zarr：3.1.5
- ossutil：1.7.19
- Supervisor：4.3.0
- 仓库目录：`/workspace/MemoryHPT_train`

Vast 的 `/workspace` 在没有额外挂载 volume 时不是跨销毁持久化存储。停止实例通常保留磁盘，destroy/recycle 会清空；最终以实例页面和 `/etc/vast-agents-guide.md` 的说明为准。任何需要保留的 checkpoint 必须先上传 OSS 或下载到本地。

### 数据快照

```text
OSS root:
oss://egovideozxwang/egoverse-zarr/so100-pick-apricot-swing-joint-load-dual-camera

Manifest:
manifests/20260808T151542Z-fa4ec6bee836.json

Remote dataset path:
/workspace/datasets/so100-pick-apricot-swing-joint-load-dual-camera
```

该快照包含 179 episodes、62,852 frames。归档约 9.107 GiB，解压后的本地目录约 9.5 GB。实测从 OSS 下载、SHA-256 校验并解压的端到端耗时约 123.8 秒，平均约 75.3 MiB/s（约 632 Mbps）。

### Camera-only History16 消融训练

```text
Hydra config:
train_zarr_pingti_right_arm_joint_load_dual_camera_history16_camera_only_scratch90k

Experiment name:
hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_scratch20k

Local run directory:
/workspace/MemoryHPT_train/logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_scratch20k

OSS artifact prefix:
oss://egovideozxwang/memoryhpt-training-artifacts/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_scratch20k/
```

训练预算是 20,000 optimizer steps，micro batch 为 2，梯度累积为 12，因此 effective batch 为 24，总样本暴露量约为 480,000。History 只包含两路 camera；joint position 和 joint load 仅使用当前时刻，executed action history 关闭。训练 action 仍然作为监督目标存在。

## 2. 新实例检查

登录命令由 Vast 实例页面提供：

```bash
ssh -p <SSH_PORT> root@<VAST_SSH_HOST>
```

登录后先检查：

```bash
cat /etc/vast-agents-guide.md
nvidia-smi
df -h /workspace
free -h
```

本数据集、代码、环境和若干 checkpoint 至少预留 50 GB；若要保留每 2,500 step 的全部 checkpoint，建议使用 100 GB 以上可用空间。

## 3. 部署私有仓库

### 方式 A：只读 deploy key

在 MemoryHPT 私有仓库设置只读 deploy key，然后在服务器上：

```bash
git clone --branch so100-hpt-training \
  git@github.com:nomorewzx/MemoryHPT.git \
  /workspace/MemoryHPT_train
```

不要把个人 GitHub 私钥复制到租用服务器。

### 方式 B：Git bundle

不希望给服务器任何 GitHub 凭证时，可从本机生成 bundle：

```bash
cd /path/to/local/MemoryHPT
git bundle create /tmp/memoryhpt.bundle so100-hpt-training

scp -P <SSH_PORT> /tmp/memoryhpt.bundle \
  root@<VAST_SSH_HOST>:/root/memoryhpt.bundle
```

服务器上执行：

```bash
git clone --branch so100-hpt-training \
  /root/memoryhpt.bundle \
  /workspace/MemoryHPT_train

cd /workspace/MemoryHPT_train
git remote set-url origin git@github.com:nomorewzx/MemoryHPT.git
git rev-parse HEAD
```

Git bundle 只包含已提交内容，因此必须先在本地提交本次实验依赖的代码和配置。

## 4. 安装训练环境

仓库部署完成后，在服务器上执行：

```bash
cd /workspace/MemoryHPT_train
bash deploy/vast/bootstrap_memoryhpt_vast.sh /workspace/MemoryHPT_train
```

脚本会：

1. 安装 Git LFS、Supervisor、curl 和 unzip；
2. 创建或复用 `/venv/main`；
3. 安装支持 RTX 5090 的 PyTorch cu128；
4. 安装已验证的 HPT 训练依赖；
5. 以 `--no-deps` editable 模式安装本仓库，避免 `pyproject.toml` 中的旧 PyTorch pin 覆盖 cu128；
6. 下载并校验 ossutil 1.7.19；
7. 验证 CUDA 和 MemoryHPT import。

进入环境：

```bash
source /venv/main/bin/activate
cd /workspace/MemoryHPT_train
```

如果 `torch.cuda.get_device_capability(0)` 返回 `(12, 0)`，但 PyTorch wheel 不包含对应 CUDA 架构，训练会失败。不要在 5090 上改回仓库默认的旧 CUDA/PyTorch wheel。

## 5. 安全同步 Aliyun OSS RAM 凭证

推荐使用专门的 RAM 用户，并把权限限制到数据下载前缀和训练 artifact 上传前缀。长期 AccessKey 只放在本机 `~/.ossutilconfig` 和租用服务器的 `/root/.ossutilconfig`，权限均为 `600`。

本机执行：

```bash
cd /path/to/local/MemoryHPT

bash deploy/vast/sync_oss_credentials.sh \
  --ssh-target root@<VAST_SSH_HOST> \
  --ssh-port <SSH_PORT> \
  --local-config ~/.ossutilconfig \
  --test-prefix oss://egovideozxwang/memoryhpt-training-artifacts
```

脚本通过 SSH/SCP 加密传输配置，不打印 AccessKey；可选测试会在 `_connectivity-tests` 下创建一个空对象，验证 upload/stat/delete 后立即删除。

服务器上确认时只查看权限和字段名，不输出字段值：

```bash
stat -c '%a %U:%G %s %n' /root/.ossutilconfig
sed -n 's/^[[:space:]]*\([^#;][^=]*\)=.*/\1=<redacted>/p' \
  /root/.ossutilconfig
```

阿里云官方说明了 ossutil 的安装、默认配置路径以及 RAM/STS 字段：[Install ossutil](https://help.aliyun.com/en/oss/developer-reference/install-ossutil)。若使用 STS，配置中还必须包含有效 `stsToken`，并确保 token 覆盖整个下载或上传时段。

## 6. 下载并解压固定数据版本

```bash
source /venv/main/bin/activate
cd /workspace/MemoryHPT_train

python egomimic/scripts/data_download/download_zarr_episodes_oss.py \
  --remote oss://egovideozxwang/egoverse-zarr/so100-pick-apricot-swing-joint-load-dual-camera \
  --manifest-key manifests/20260808T151542Z-fa4ec6bee836.json \
  --output-dir /workspace/datasets/so100-pick-apricot-swing-joint-load-dual-camera \
  --endpoint oss-cn-beijing.aliyuncs.com \
  --workers 8 \
  --parallel 1
```

下载器会逐 episode：

1. 下载到 `.partial`；
2. 校验 archive SHA-256；
3. 解压到 staging；
4. 校验解压后的 tree SHA-256；
5. 原子 rename 成最终 `.zarr` 目录；
6. 默认删除传输 archive。

验证：

```bash
DATASET=/workspace/datasets/so100-pick-apricot-swing-joint-load-dual-camera

find "$DATASET" -mindepth 1 -maxdepth 1 \
  -type d -name '*.zarr' | wc -l
du -sh "$DATASET"
find "$DATASET" -type f \
  \( -name '*.tar' -o -name '*.tar.gz' -o -name '*.zip' \) | wc -l
```

预期分别为 179、约 9.5 GB、0 个残留 archive。增量添加 episode 和 manifest 机制详见 [oss_zarr_episode_transfer.md](oss_zarr_episode_transfer.md)。

## 7. 先做 smoke test

正式训练前，用 1% norm stats 和一个 optimizer step 验证数据、模型、反向传播和显存：

```bash
source /venv/main/bin/activate
cd /workspace/MemoryHPT_train
export PINGTI_HPT_JOINT_LOAD_ZARR_ROOT=/workspace/datasets/so100-pick-apricot-swing-joint-load-dual-camera

python egomimic/trainHydra.py \
  --config-name=train_zarr_pingti_right_arm_joint_load_dual_camera_history16_camera_only_scratch90k \
  trainer.max_steps=1 \
  trainer.accumulate_grad_batches=12 \
  model.scheduler.T_max=1 \
  norm_stats.sample_frac=0.01 \
  callbacks.model_checkpoint.every_n_train_steps=1 \
  callbacks.model_checkpoint.save_last=false \
  description=hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_smoke1
```

本次 smoke test 得到有限 loss，并成功完成 12 个 micro-batch 的梯度累积、backward 和 optimizer update。

## 8. 使用 Supervisor 启动正式训练

Supervisor 配置保存在：

```text
deploy/vast/memoryhpt_history16_camera_only_20k.supervisor.conf
```

安装并注册：

```bash
RUN_DIR=/workspace/MemoryHPT_train/logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_scratch20k

mkdir -p "$RUN_DIR"
install -m 0644 \
  /workspace/MemoryHPT_train/deploy/vast/memoryhpt_history16_camera_only_20k.supervisor.conf \
  /etc/supervisor/conf.d/memoryhpt_history16_camera_only_20k.conf

supervisorctl reread
supervisorctl update
```

先启动 trainer，确认进入 `RUNNING` 后再启动同步器：

```bash
supervisorctl start memoryhpt_history16_camera_only_20k
supervisorctl status memoryhpt_history16_camera_only_20k

supervisorctl start memoryhpt_history16_camera_only_20k_oss_sync
supervisorctl status \
  memoryhpt_history16_camera_only_20k \
  memoryhpt_history16_camera_only_20k_oss_sync
```

配置使用 `autostart=false` 和 `autorestart=false`，防止重启系统后无意重复启动或从头覆盖实验。发生实例重启后必须人工检查 checkpoint，再决定 scratch 或 resume。

## 9. 查看状态、step、loss 和 GPU

Supervisor 状态：

```bash
supervisorctl status memoryhpt_history16_camera_only_20k
```

实时训练 stdout/stderr：

```bash
supervisorctl tail -f memoryhpt_history16_camera_only_20k
```

或：

```bash
tail -F /workspace/MemoryHPT_train/logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_scratch20k/supervisor.log
```

`Ctrl+C` 只退出日志查看，不会停止训练。不要误用 `supervisorctl stop`。

最近一次显式打印的 step：

```bash
grep -oE 'step=[0-9]+' \
  /workspace/MemoryHPT_train/logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_scratch20k/supervisor.log \
  | tail -1
```

当前模型 loss 使用 `on_epoch=True`，`metrics.csv` 在 epoch 结束前可能不存在或没有新行。本数据集约每 2,619 optimizer steps 完成一个 epoch。查看已落盘指标：

```bash
tail -n 10 \
  /workspace/MemoryHPT_train/logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_scratch20k/csv/version_0/metrics.csv
```

checkpoint 每 2,500 optimizer steps 保存：

```bash
ls -lh \
  /workspace/MemoryHPT_train/logs/pingti_hpt/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_scratch20k/checkpoints/
```

GPU：

```bash
watch -n 2 nvidia-smi
```

## 10. 自动回传 checkpoint 和日志

Supervisor 的第二个 program 调用：

```text
egomimic/scripts/data_upload/sync_training_run_oss.sh
```

它每 300 秒执行一次增量同步：

- 普通日志、Hydra config、norm stats 和 metrics 使用 `ossutil cp --update`；
- 普通目录同步排除 `*.ckpt`，避免读到正在写入的 checkpoint；
- checkpoint 单独计算 SHA-256，并用 `torch.load` 验证 Lightning `state_dict`；
- checkpoint 在验证期间发生变化时会跳过，下轮重试；
- trainer 退出后，无论成功或失败，都会执行最多三次最终同步。

同步日志：

```bash
supervisorctl tail -f memoryhpt_history16_camera_only_20k_oss_sync
```

远端检查：

```bash
ossutil ls \
  oss://egovideozxwang/memoryhpt-training-artifacts/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_scratch20k/ \
  --recursive
```

## 11. 从 checkpoint 恢复

恢复同一个训练时使用 `ckpt_path`，它会恢复模型、optimizer、scheduler 和 Lightning global step。`trainer.max_steps` 和 `T_max` 仍设置为最终目标 20,000：

```bash
python egomimic/trainHydra.py \
  --config-name=train_zarr_pingti_right_arm_joint_load_dual_camera_history16_camera_only_scratch90k \
  ckpt_path=/path/to/last.ckpt \
  trainer.max_steps=20000 \
  model.scheduler.T_max=20000 \
  callbacks.model_checkpoint.every_n_train_steps=2500 \
  description=hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_scratch20k_resume
```

不要同时设置 `ckpt_path` 和 `init_from_checkpoint`。后者只加载权重并新建 optimizer/scheduler，适用于 finetune，不是中断恢复。

## 12. 下载结果到本地与安全退租

本地可直接从 OSS 下载整个 artifact prefix：

```bash
ossutil cp \
  oss://egovideozxwang/memoryhpt-training-artifacts/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_scratch20k/ \
  /path/to/local/results/history16_camera_only_20k/ \
  --recursive \
  --update \
  --jobs 8 \
  --parallel 4
```

退租前至少确认：

```bash
supervisorctl status \
  memoryhpt_history16_camera_only_20k \
  memoryhpt_history16_camera_only_20k_oss_sync

ossutil ls \
  oss://egovideozxwang/memoryhpt-training-artifacts/hpt_fm_so100_pick_apricot_swing_dual_camera_base_history16_camera_only_scratch20k/checkpoints/ \
  --recursive
```

确认最终 checkpoint、`norm_stats.json`、Hydra config、`metrics.csv` 和训练日志均在 OSS 后，再删除服务器上的 `/root/.ossutilconfig` 或直接 destroy 实例。若实例曾由不受信任的人访问，应在 RAM 控制台旋转 AccessKey；仅删除远端文件不能撤销已经泄露的凭证。

## 13. 常见问题

### norm stats 阶段 GPU 为 0%

正常。该阶段主要从 Zarr 读取 joint/load/action 并在 CPU 上计算分位数。本数据集全量统计实测约 165 秒。

### `metrics.csv` 暂时不存在

当前 loss 是 epoch-level logging。先看 `supervisor.log`、GPU 和 checkpoint；第一次 epoch 结束后再看 CSV。

### `OpenCVCamera failed to set fps`

这是机器人 rollout 的摄像头格式/FPS 协商问题，与云端 headless 训练无关。云端只需 `opencv-python-headless`。

### OSS 下载中断

原样重跑下载命令。已完成 episode 会由 `.egoverse_oss_state.json` 跳过，成功数据不会重新下载。

### Supervisor 显示 `EXITED`

训练正常达到 `max_steps` 后也会是 `EXITED`。结合 `supervisor.log` 末尾、exit status、最终 checkpoint 和 OSS sync 状态判断成功或失败。

## 14. 文件索引

- `deploy/vast/bootstrap_memoryhpt_vast.sh`：RTX 5090 训练环境和 ossutil 安装
- `deploy/vast/sync_oss_credentials.sh`：不打印密钥的凭证同步与写权限验证
- `deploy/vast/memoryhpt_history16_camera_only_20k.supervisor.conf`：正式 trainer + artifact sync 配置
- `egomimic/scripts/data_upload/sync_training_run_oss.sh`：周期增量回传
- `egomimic/scripts/data_upload/upload_zarr_episodes_oss.py`：episode-wise 数据集上传
- `egomimic/scripts/data_download/download_zarr_episodes_oss.py`：manifest 固定版本下载、校验和解压
- `docs/oss_zarr_episode_transfer.md`：Zarr episode bundle/manifest 设计
