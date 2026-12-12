# EgoVerse Zarr 数据集按 episode 同步到 Aliyun OSS

完整的 Vast.ai 环境、凭证、Supervisor 训练和 artifact 回传流程见 [vast_training_operations.md](vast_training_operations.md)。

这套工具把数据集根目录下的每个 `*.zarr` episode 打成一个独立归档，并通过 JSON manifest 描述一个完整的数据集版本。它适合 episode 持续增加的情况：再次运行上传命令时，已有且内容未变化的 episode 不会重新打包或上传，只会上传新增 episode，并发布一个新的 manifest。

## 文件与 OSS 布局

- 上传脚本：`egomimic/scripts/data_upload/upload_zarr_episodes_oss.py`
- 下载脚本：`egomimic/scripts/data_download/download_zarr_episodes_oss.py`
- 默认归档：portable `tar.gz`，gzip level 1
- 完整性校验：归档 SHA-256 + 解压后文件树 SHA-256

假设远端 namespace 是 `oss://BUCKET/egoverse/so100-swing`，对象布局如下：

```text
oss://BUCKET/egoverse/so100-swing/
├── episodes/
│   ├── episode_000000.zarr/<archive-sha256>.tar.gz
│   └── episode_000001.zarr/<archive-sha256>.tar.gz
└── manifests/
    ├── <manifest-id>.json
    └── latest.json
```

episode bundle 和带 ID 的 manifest 都是不可变对象。上传端先完成所有 bundle，再上传版本 manifest，最后更新 `latest.json`，所以下载端不会读到只上传了一半的数据集版本。

## 前提

两端需要：

- Python 3.11 或更高版本；
- 本仓库代码；
- `ossutil` 或 `ossutil64`；
- 能访问对应 bucket 的 OSS 凭证。

脚本不读取或保存 AccessKey；凭证仍由 `ossutil` 自己的配置文件管理。可以让 `ossutil` 使用默认配置，也可以显式传入 `--config-file /path/to/config`。

## 上传

先做只读检查：

```bash
cd /home/zxwang/repos/fork_egoverse/EgoVerse

python egomimic/scripts/data_upload/upload_zarr_episodes_oss.py \
  --dataset-root /path/to/egoverse-zarr/so100-swing \
  --remote oss://BUCKET/egoverse/so100-swing \
  --endpoint oss-cn-beijing.aliyuncs.com \
  --workers 4 \
  --parallel 4 \
  --dry-run
```

确认后执行上传：

```bash
python egomimic/scripts/data_upload/upload_zarr_episodes_oss.py \
  --dataset-root /path/to/egoverse-zarr/so100-swing \
  --remote oss://BUCKET/egoverse/so100-swing \
  --endpoint oss-cn-beijing.aliyuncs.com \
  --workers 4 \
  --parallel 4
```

默认会在数据集根目录保存 `.egoverse_oss_manifest.json`，便于记录刚刚发布的 manifest ID。

### 后续 append episode

将新的 `episode_xxxxxx.zarr` 放进同一数据集根目录，然后原样重跑上传命令即可。上传端会：

1. 读取远端 `manifests/latest.json`；
2. 跳过没有变化的 episode；
3. 只打包并上传新的 episode；
4. 保留旧 manifest 中已有、但本机当前没有的 episode；
5. 发布包含新旧全部 episode 的新 manifest。

同名 episode 的内容发生变化时，脚本默认报错，以防静默改写训练数据。确定要发布替代版本时才使用：

```bash
... --allow-replace
```

新的内容仍会写入新的 SHA-256 对象；旧 bundle 不会被删除，因此旧 manifest 仍然可复现。

## Vast.ai 下载和恢复

以下示例假设仓库在 `/workspace/EgoVerse`，数据落到 `/workspace/datasets/so100-swing`：

```bash
cd /workspace/EgoVerse

python egomimic/scripts/data_download/download_zarr_episodes_oss.py \
  --remote oss://BUCKET/egoverse/so100-swing \
  --output-dir /workspace/datasets/so100-swing \
  --endpoint oss-cn-beijing.aliyuncs.com \
  --workers 8 \
  --parallel 4
```

下载过程会按 episode 并行执行以下步骤：下载到 `.partial`、校验归档 SHA-256、在 staging 目录解压、校验解压后的内容树，最后通过同一文件系统内的 rename 原子加入输出目录。某些 episode 失败时，已经成功的 episode 和本地 state 会保留；重跑同一命令即可继续。

下载完成后的数据根目录可以直接交给训练配置，例如：

```bash
export PINGTI_HPT_JOINT_LOAD_ZARR_ROOT=/workspace/datasets/so100-swing
```

### 固定训练数据版本

默认下载 `manifests/latest.json`。为了让某次实验严格可复现，记录上传输出中的 manifest ID，并固定下载版本：

```bash
python egomimic/scripts/data_download/download_zarr_episodes_oss.py \
  --remote oss://BUCKET/egoverse/so100-swing \
  --manifest-key manifests/20260808T120000Z-0123456789ab.json \
  --output-dir /workspace/datasets/so100-swing-20260808 \
  --endpoint oss-cn-beijing.aliyuncs.com
```

### 只下载指定 episode

`--episode` 可以重复：

```bash
... \
  --episode episode_000120.zarr \
  --episode episode_000121.zarr
```

### 输出目录已有数据

- 若已有 episode 与 manifest 的内容哈希相同，脚本会验证并接管，不会重新下载；
- 若本地 state 已记录相同归档，脚本直接跳过；
- 若同名 episode 内容不同，默认停止；
- 显式使用 `--replace-existing` 时，旧目录会移到 `.egoverse_replaced/`，不会直接删除。

## 并发与临时空间

- `--workers`：同时处理多少个 episode；
- `--parallel`：每个 `ossutil cp` 内部使用多少个 multipart 并发；
- 总网络并发上限大约是 `workers × parallel`，但小文件归档或 OSS 客户端可能不会占满；
- 上传端最多同时存在约 `workers` 个临时归档；空间紧张时用 `--work-dir /large/local/disk/tmp`；
- 下载端默认把临时文件放在输出目录的 `.egoverse_oss_cache`，确保 staging 到最终 episode 的 rename 位于同一文件系统；
- 默认成功解压后删除归档；用 `--keep-archives` 可以保留，以便另一份输出目录复用。

建议从上传 `workers=4, parallel=4`、下载 `workers=8, parallel=4` 开始。若跨境链路不稳定或服务端限流，先降低 `workers`；如果单连接吞吐低且 CPU、磁盘和带宽仍有余量，再逐步增加。

不需要 gzip 压缩、希望减少本地 CPU 时间时，可在上传端选择 `--archive-format tar`。对应格式会写入 manifest，下载端无需额外参数。

## 常用诊断

查看完整参数：

```bash
python egomimic/scripts/data_upload/upload_zarr_episodes_oss.py --help
python egomimic/scripts/data_download/download_zarr_episodes_oss.py --help
```

检查 OSS CLI 自己是否能访问 namespace：

```bash
ossutil stat oss://BUCKET/egoverse/so100-swing/manifests/latest.json \
  -e oss-cn-beijing.aliyuncs.com
```

如果 Vast.ai 与北京 OSS 之间的实测吞吐不理想，脚本的 episode 级并发能够隐藏一部分单流延迟，但不能消除跨境出口瓶颈。最终应以同一台 Vast 实例上的一次实际下载 benchmark 决定 `workers` 和 `parallel`。
