#!/usr/bin/env bash
set -Eeuo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT

cp "$script_dir/run_cfp_modes_when_gpu_free.sh" "$tmpdir/"

cat > "$tmpdir/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
set -Eeuo pipefail

state="${FAKE_NVIDIA_STATE:?}"
count=0
if [[ -f "$state" ]]; then
    count="$(cat "$state")"
fi
count=$((count + 1))
echo "$count" > "$state"

args="$*"
if [[ "$args" == *"memory.total"* ]]; then
    printf '0, 18342, 24576\n1, 22994, 24576\n'
else
    if [[ "$count" -lt 3 ]]; then
        printf '0, 18342\n1, 22994\n'
    else
        printf '0, 0\n1, 22994\n'
    fi
fi
EOF
chmod +x "$tmpdir/nvidia-smi"

output="$(
    cd "$tmpdir"
    PATH="$tmpdir:$PATH" \
    FAKE_NVIDIA_STATE="$tmpdir/nvidia_count" \
    DRY_RUN=1 \
    CHECK_INTERVAL=0 \
    MAX_USED_MB=1000 \
    MODES=1 \
    ./run_cfp_modes_when_gpu_free.sh
)"

command_line="$(printf '%s\n' "$output" | grep '^Command:')"

if [[ "$command_line" != *"--gpus 0 --max-epoch 30"* ]]; then
    printf 'Expected clean GPU id in command, got:\n%s\n' "$command_line" >&2
    exit 1
fi

if [[ "$command_line" == *"No GPU under"* ]]; then
    printf 'wait log leaked into command line:\n%s\n' "$command_line" >&2
    exit 1
fi

printf 'runner gpu selection test passed\n'
