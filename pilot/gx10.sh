#!/usr/bin/env bash
# Run inside NVIDIA PyTorch 25.08 on the GX10, from the VTLM directory.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$(uname -m)" != aarch64 || ! -f /etc/os-release ]]; then
    echo "GX10 pod only. Expected aarch64 Linux." >&2
    exit 1
fi
: "${VTLM_HOME:?Set VTLM_HOME to a writable persistent folder outside this repository}"
if [[ "$VTLM_HOME" != /* ]]; then
    echo "VTLM_HOME must be absolute." >&2
    exit 1
fi
export HF_HOME="$VTLM_HOME/huggingface" UV_CACHE_DIR="$VTLM_HOME/uv-cache"
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
envdir="$VTLM_HOME/venv-25.08"
py="$envdir/bin/python"
data="$VTLM_HOME/data"
mkdir -p "$VTLM_HOME"
case "${1:-}" in
    setup)
        command -v uv >/dev/null || { echo "Install uv in the pod first." >&2; exit 1; }
        base="$(command -v python3)"
        "$base" -c 'import sys, torch
if sys.version_info[:2] != (3, 12) or "nv25.08" not in torch.__version__ or not torch.cuda.is_available():
    raise SystemExit("Expected NVIDIA 25.08 system Python 3.12 and CUDA. No changes made.")'
        if [[ ! -x "$py" ]]; then
            uv venv --system-site-packages --python "$base" "$envdir"
        fi
        uv pip install --python "$py" --no-deps --only-binary :all: -r pilot/requirements-gx10.txt
        "$py" -m pilot.preflight
        HF_HUB_OFFLINE=1 "$py" -m unittest discover -s tests -v
        ;;
    smoke|pilot)
        stage="$1"
        precision="${PRECISION:-bf16}"
        output="$VTLM_HOME/runs/${RUN_ID:-$stage-$precision}"
        if [[ -e "$output" ]]; then
            echo "Run exists. Set RUN_ID to a fresh directory name." >&2
            exit 1
        fi
        "$py" -m pilot.preflight
        if [[ "$stage" == smoke ]]; then
            "$py" -m pilot.data "$data" --download --images "${IMAGES:-selected}" --smoke
            revision=()
            if [[ -n "${MODEL_SHA:-}" ]]; then revision=(--revision "$MODEL_SHA"); fi
        else
            smoke="$VTLM_HOME/runs/${SMOKE_ID:-smoke-$precision}"
            [[ -s "$smoke/summary.json" ]] || { echo "Complete the pod smoke run first." >&2; exit 1; }
            sha="$("$py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["revision"])' "$smoke/environment.json")"
            revision=(--revision "$sha")
            "$py" -m pilot.data "$data" --download --images "${IMAGES:-selected}"
        fi
        "$py" -m pilot.run "$data/$stage.json" "$output" --precision "$precision" "${revision[@]}"
        ;;
    *)
        echo "Usage: bash pilot/gx10.sh setup|smoke|pilot" >&2
        exit 2
        ;;
esac
