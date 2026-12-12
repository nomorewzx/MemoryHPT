#!/usr/bin/env bash

# Copy an existing ossutil v1 configuration over SSH without printing secrets.
# Optionally verifies write/read/delete permission using an isolated test object.

set -euo pipefail

ssh_target=
ssh_port=22
identity_file=
local_config=${HOME}/.ossutilconfig
remote_config=/root/.ossutilconfig
test_prefix=

usage() {
    cat <<'EOF'
Usage: sync_oss_credentials.sh --ssh-target USER@HOST [options]

Options:
  --ssh-port PORT             SSH port (default: 22)
  --identity-file PATH        Optional SSH private key
  --local-config PATH         Local ossutil v1 config (default: ~/.ossutilconfig)
  --remote-config PATH        Remote config path (default: /root/.ossutilconfig)
  --test-prefix OSS_URI       Verify upload/stat/delete under this prefix

The config content is transferred by scp and is never printed.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --ssh-target)
            ssh_target=$2
            shift 2
            ;;
        --ssh-port)
            ssh_port=$2
            shift 2
            ;;
        --identity-file)
            identity_file=$2
            shift 2
            ;;
        --local-config)
            local_config=$2
            shift 2
            ;;
        --remote-config)
            remote_config=$2
            shift 2
            ;;
        --test-prefix)
            test_prefix=$2
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "$ssh_target" ]]; then
    echo "--ssh-target is required" >&2
    exit 2
fi
if [[ ! "$ssh_target" =~ ^[A-Za-z0-9_.@-]+$ ]]; then
    echo "Unsafe SSH target: $ssh_target" >&2
    exit 2
fi
if [[ ! "$ssh_port" =~ ^[0-9]+$ ]] || ((ssh_port < 1 || ssh_port > 65535)); then
    echo "Invalid SSH port: $ssh_port" >&2
    exit 2
fi
if [[ ! "$remote_config" =~ ^/[A-Za-z0-9_./-]+$ ]]; then
    echo "Remote config must be a simple absolute path." >&2
    exit 2
fi
if [[ ! -f "$local_config" ]]; then
    echo "Local ossutil config not found: $local_config" >&2
    exit 2
fi
for required_key in accessKeyID accessKeySecret endpoint; do
    if ! grep -Eq "^[[:space:]]*${required_key}[[:space:]]*=" "$local_config"; then
        echo "Local config is missing $required_key" >&2
        exit 2
    fi
done
if [[ -n "$test_prefix" && ! "$test_prefix" =~ ^oss://[A-Za-z0-9._/-]+$ ]]; then
    echo "Unsafe OSS test prefix: $test_prefix" >&2
    exit 2
fi

ssh_options=(-p "$ssh_port" -o BatchMode=yes -o ConnectTimeout=15)
scp_options=(-P "$ssh_port" -o BatchMode=yes -o ConnectTimeout=15)
if [[ -n "$identity_file" ]]; then
    ssh_options+=(-i "$identity_file")
    scp_options+=(-i "$identity_file")
fi

chmod 600 "$local_config"
scp "${scp_options[@]}" "$local_config" "$ssh_target:$remote_config"

ssh "${ssh_options[@]}" "$ssh_target" bash -s -- "$remote_config" <<'REMOTE'
set -euo pipefail
remote_config=$1
chmod 600 "$remote_config"
stat -c '%a %U:%G %s %n' "$remote_config"
/usr/local/bin/ossutil --version
REMOTE

if [[ -n "$test_prefix" ]]; then
    test_object="${test_prefix%/}/_connectivity-tests/credential-check-$(date -u +%Y%m%dT%H%M%SZ)-$$.txt"
    ssh "${ssh_options[@]}" "$ssh_target" bash -s -- "$test_object" <<'REMOTE'
set -euo pipefail
test_object=$1
test_file=$(mktemp /tmp/memoryhpt-oss-write-test.XXXXXX)
cleanup() {
    rm -f -- "$test_file"
}
trap cleanup EXIT

/usr/local/bin/ossutil cp "$test_file" "$test_object" --force
/usr/local/bin/ossutil stat "$test_object" >/dev/null
/usr/local/bin/ossutil rm "$test_object" --force
if /usr/local/bin/ossutil stat "$test_object" >/dev/null 2>&1; then
    echo "Test object still exists after deletion: $test_object" >&2
    exit 1
fi
echo "OSS upload/stat/delete verification passed."
REMOTE
fi

echo "OSS credential installed at $ssh_target:$remote_config with mode 600."
