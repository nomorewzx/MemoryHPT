#!/usr/bin/env bash

# Bootstrap the verified MemoryHPT training runtime on a Vast.ai Ubuntu image.
# The repository must already exist; private GitHub credentials are deliberately
# kept outside this script.

set -euo pipefail

repo_dir=${1:-/workspace/MemoryHPT_train}
venv_dir=${MEMORYHPT_VENV_DIR:-/venv/main}

if [[ $EUID -ne 0 ]]; then
    echo "Run this bootstrap as root on the Vast instance." >&2
    exit 2
fi
if [[ ! -f "$repo_dir/egomimic/trainHydra.py" ]]; then
    echo "MemoryHPT repository not found at: $repo_dir" >&2
    exit 2
fi

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
    -o Dpkg::Options::=--force-confold \
    ca-certificates \
    curl \
    git \
    git-lfs \
    supervisor \
    unzip

if ! command -v python3.12 >/dev/null 2>&1; then
    echo "python3.12 is required; select a Vast image that provides it." >&2
    exit 2
fi
if [[ ! -x "$venv_dir/bin/python" ]]; then
    python3.12 -m venv "$venv_dir"
fi

python_bin="$venv_dir/bin/python"
"$python_bin" -m pip install --upgrade pip setuptools wheel

# RTX 5090 (SM 12.0 / Blackwell) needs a CUDA 12.8-capable PyTorch wheel.
"$python_bin" -m pip install --upgrade \
    --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.10.0 \
    torchvision==0.25.0

# Minimal, verified HPT training environment. Install the repository itself
# with --no-deps below so pyproject's older torch pin cannot replace cu128.
"$python_bin" -m pip install \
    av==15.1.0 \
    boto3 \
    cmeel-tinyxml2==10.0.0 \
    cmeel-urdfdom==4.0.1 \
    cloudpathlib \
    einops==0.8.2 \
    gpustat \
    h5py==3.16.0 \
    hydra-core==1.4.0.dev1 \
    hydra-submitit-launcher==1.2.0 \
    lightning==2.6.1 \
    matplotlib==3.10.9 \
    numcodecs==0.16.5 \
    numpy==2.2.6 \
    omegaconf==2.4.0.dev10 \
    opencv-python-headless==4.13.0.92 \
    overrides==7.7.0 \
    packaging \
    pandas==2.3.3 \
    placo==0.9.16 \
    positional-encodings==6.0.4 \
    prettytable \
    pyarrow \
    pynvml \
    pyquaternion==0.9.9 \
    pytest \
    pyyaml \
    rich==15.0.0 \
    scipy==1.17.1 \
    simplejpeg==1.9.0 \
    submitit \
    tabulate==0.10.0 \
    termcolor \
    timm==1.0.26 \
    transformers==5.3.0 \
    wandb==0.24.2 \
    zarr==3.1.5
"$python_bin" -m pip install --editable "$repo_dir" --no-deps

ossutil_version=1.7.19
ossutil_sha256=dcc512e4a893e16bbee63bc769339d8e56b21744fd83c8212a9d8baf28767343
ossutil_url="https://gosspublic.alicdn.com/ossutil/${ossutil_version}/ossutil-v${ossutil_version}-linux-amd64.zip"
ossutil_tmp=$(mktemp -d /tmp/memoryhpt-ossutil.XXXXXX)
cleanup() {
    rm -rf -- "$ossutil_tmp"
}
trap cleanup EXIT

curl --fail --location --retry 3 \
    --output "$ossutil_tmp/ossutil.zip" \
    "$ossutil_url"
printf '%s  %s\n' "$ossutil_sha256" "$ossutil_tmp/ossutil.zip" \
    | sha256sum --check --status
unzip -q "$ossutil_tmp/ossutil.zip" -d "$ossutil_tmp/unpacked"
ossutil_source=$(find "$ossutil_tmp/unpacked" -type f -name ossutil -print -quit)
if [[ -z "$ossutil_source" ]]; then
    echo "ossutil executable was not present in the verified archive." >&2
    exit 2
fi
install -m 0755 "$ossutil_source" /usr/local/bin/ossutil

git lfs install --system
systemctl enable supervisor >/dev/null 2>&1 || true
systemctl start supervisor >/dev/null 2>&1 || true

"$python_bin" - <<'PY'
import torch
import torchvision
from egomimic.algo.hpt import HPTModel, TemporalMemory

print("torch", torch.__version__)
print("torchvision", torchvision.__version__)
print("cuda_available", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available")
print("gpu", torch.cuda.get_device_name(0))
print("capability", torch.cuda.get_device_capability(0))
print("MemoryHPT imports OK", HPTModel.__name__, TemporalMemory.__name__)
PY

/usr/local/bin/ossutil --version
supervisord --version
echo "MemoryHPT Vast runtime is ready: $venv_dir"
