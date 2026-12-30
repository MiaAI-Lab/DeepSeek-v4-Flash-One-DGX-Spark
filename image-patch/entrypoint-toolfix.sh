#!/usr/bin/env bash
# Boot fix for NVIDIA 26.02 vLLM + xgrammar 0.1.27 tool-calling 500.
# https://forums.developer.nvidia.com/t/nvcr-io-nvidia-vllm-26-07-py3-tool-calling-requests-500/378582/1
# vLLM build calls xgrammar.normalize_tool_choice (exists >= 0.2.4) but the
# image pins xgrammar==0.1.27. Pin xgrammar==0.2.4 with --no-deps so pip
# does not downgrade transformers or upgrade apache-tvm-ffi (which breaks
# the image's tilelang import; see issue #15).
set -Eeuo pipefail
PY=/opt/runtime-venv/bin/pip
err="$(mktemp)"
trap 'rm -f "$err"' EXIT
"$PY" install -q --no-deps "xgrammar==0.2.4" 2>"$err" || { cat "$err" >&2; exit 1; }
echo "[toolfix] xgrammar==0.2.4 installed (--no-deps)" >&2
