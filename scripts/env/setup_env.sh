#!/usr/bin/env bash
# Build the EmoPrism inference environment in one go.
#
#   bash scripts/env/setup_env.sh <env_prefix> [--no-check]
#
# What you get: Python 3.11, FFmpeg 7 (shared libs, needed by torchcodec to decode m4a/mp4),
# and the exact Python packages in requirements-inference.lock.txt (torch 2.10.0 CUDA 12.8,
# vLLM 0.19.1, transformers 4.57.6, ...). Nothing outside <env_prefix> is touched.
#
# Needs: conda / mamba / micromamba (FFmpeg comes from conda-forge), internet access to conda-forge
# and PyPI, and for GPU use an NVIDIA driver that supports CUDA 12.8 (R570 or newer).
#
# Optional environment variables:
#   LOCK_FILE       a different pin list (default: requirements-inference.lock.txt next to this script)
#   PIP_EXTRA_ARGS  extra pip arguments, e.g. a mirror:  "--index-url https://pypi.tuna.tsinghua.edu.cn/simple"
#                   or "--isolated --index-url https://pypi.org/simple" to ignore a machine-wide pip.conf
#
# Use the environment afterwards with:   source <env_prefix>/emoprism_env.sh
set -euo pipefail

PREFIX="${1:?usage: setup_env.sh <env_prefix> [--no-check]}"
CHECK=1
[ "${2:-}" = "--no-check" ] && CHECK=0
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCK="${LOCK_FILE:-$HERE/requirements-inference.lock.txt}"
[ -f "$LOCK" ] || { echo "pin list not found: $LOCK" >&2; exit 1; }
[ ! -e "$PREFIX" ] || { echo "$PREFIX already exists; choose a new path or remove it first" >&2; exit 1; }
CONDA="${CONDA_EXE:-$(command -v conda || command -v mamba || command -v micromamba || true)}"
[ -n "$CONDA" ] || { echo "conda, mamba or micromamba is required (FFmpeg 7 libraries come from conda-forge)" >&2; exit 1; }

# 1) interpreter + FFmpeg first, pip packages second, so conda never has to reason about pip-installed files.
#    FFmpeg must be 7.x: torchcodec 0.10 ships loaders for FFmpeg 4-8 but its FFmpeg 8 loader expects 8.0 sonames.
"$CONDA" create -y -p "$PREFIX" --override-channels -c conda-forge "python=3.11" "ffmpeg>=7,<8"

# 2) python packages, pinned
# shellcheck disable=SC2086
"$PREFIX/bin/python" -m pip install --no-input ${PIP_EXTRA_ARGS:-} -r "$LOCK"

# 3) activation helper: PATH for the ffmpeg binary, LD_LIBRARY_PATH for torchcodec's dlopen of the FFmpeg libraries
cat > "$PREFIX/emoprism_env.sh" <<EOF
# source this file to use the EmoPrism inference environment
export PATH="$PREFIX/bin:\$PATH"
export LD_LIBRARY_PATH="$PREFIX/lib:\${LD_LIBRARY_PATH:-}"
EOF

# 4) self-check: imports, torchcodec decoding a synthetic m4a, and (if a GPU is visible) CUDA
if [ "$CHECK" = 1 ]; then
    # shellcheck disable=SC1090
    source "$PREFIX/emoprism_env.sh"
    TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
    ffmpeg -v error -f lavfi -i "sine=frequency=440:duration=1" -c:a aac "$TMP/probe.m4a"
    "$PREFIX/bin/python" - "$TMP/probe.m4a" <<'PY'
import sys
import torch, torchaudio, torchcodec, transformers, vllm
from torchcodec.decoders import AudioDecoder

samples = AudioDecoder(sys.argv[1], sample_rate=16000).get_all_samples()
assert samples.data.shape[-1] > 15000, f"m4a decoding returned {samples.data.shape}"
print(f"python {sys.version.split()[0]} | torch {torch.__version__} (cuda {torch.version.cuda}) | "
      f"transformers {transformers.__version__} | vllm {vllm.__version__} | torchcodec {torchcodec.__version__}")
print(f"m4a decode ok: {samples.data.shape[-1]} samples at 16 kHz")
if torch.cuda.is_available():
    print(f"GPU ok: {torch.cuda.get_device_name(0)}")
else:
    print("no usable GPU (a CUDA 12.8 build needs an NVIDIA driver of R570 or newer); CPU-only checks passed")
PY
fi

echo "done: source $PREFIX/emoprism_env.sh"
