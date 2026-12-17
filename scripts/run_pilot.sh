#!/usr/bin/env bash
# Run the safety pilot evaluation end to end: score the models, write report.md and compare.html,
# then open both.
#
# Usage (from anywhere in the repository):
#   scripts/run_pilot.sh                    # CPU models on the CPU
#   scripts/run_pilot.sh --gpu              # CPU + GPU models on cuda:0
#   scripts/run_pilot.sh --gpu --device cuda:1
#   scripts/run_pilot.sh --models "vela2-0.3b audit-small"   # just these
#   scripts/run_pilot.sh --no-open
#
# Each run writes into a new folder, .data/safety-pilot/runs/<timestamp>/, that holds a copy of the
# pilot, the per-model predictions, report.md and compare.html. So predictions from earlier runs
# never end up in this run's report.
#
# Local packages are taken from .models/ (see scripts/download_models.sh). The other models
# load by hub id into the Hugging Face cache, and download on first use.
#
# compare.html holds the text of in-house rows: read it on this machine only, never share it.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Models that run on a CPU in reasonable time and memory (at most about 10 GB).
CPU_MODELS="vela2-0.3b vela2-0.8b vela3-fast vela3.1-fast vela3.1-pico-150m vela3.1-pico-380m audit-small"
# Models that need a dedicated GPU (memory figures from scripts/safety_pilot/run.py).
GPU_MODELS="vela2-4b vela2-9b vela3-lite vela3-mini vela3-flash vela3-turbo audit-large audit-9b"

# Local package folders: run.py name -> folder under .models/ (empty for a hub model).
package_dir() {
  case "$1" in
    vela3-fast) echo vela3-fast ;;
    vela3.1-fast) echo vela3.1-fast ;;
    vela3.1-pico-150m) echo vela3.1-pico-150m ;;
    vela3.1-pico-380m) echo vela3.1-pico-380m ;;
    audit-small) echo audit-small ;;
    audit-large) echo audit-large ;;
    audit-9b) echo audit-9b ;;
  esac
}

MODE=cpu
DEVICE=""
MODELS=""
OPEN=1
PILOT_SRC=".data/safety-pilot/pilot"
MODELS_DIR="${MODELS_DIR:-.models}"

usage() { sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --cpu) MODE=cpu ;;
    --gpu) MODE=gpu ;;
    --device) DEVICE="$2"; shift ;;
    --models) MODELS="$2"; shift ;;
    --pilot) PILOT_SRC="$2"; shift ;;
    --no-open) OPEN=0 ;;
    -h|--help) usage ;;
    *) echo "unknown option: $1" >&2; usage 2 ;;
  esac
  shift
done

if [ "$MODE" = gpu ]; then
  DEVICE="${DEVICE:-cuda:0}"
  MODELS="${MODELS:-$CPU_MODELS $GPU_MODELS}"
else
  DEVICE="${DEVICE:-cpu}"
  MODELS="${MODELS:-$CPU_MODELS}"
fi

# The models need the `vela` extra (transformers 5.17+, accelerate, ...); a plain `uv run` leaves it out.
if command -v uv >/dev/null; then
  PY=(uv run --extra vela python)
else
  PY=(python)
  python -c "import accelerate, safetensors, tokenizers, PIL" 2>/dev/null || {
    echo "the vela runtime is missing: pip install -e '.[vela]'" >&2
    exit 1
  }
fi

[ -f "$PILOT_SRC/pilot.jsonl" ] || {
  echo "no pilot.jsonl in $PILOT_SRC: draw the pilot first (python -m scripts.safety_pilot.sample)" >&2
  exit 1
}

if [[ "$DEVICE" == cuda* ]]; then
  "${PY[@]}" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || {
    echo "device $DEVICE asked for, but torch sees no CUDA GPU" >&2
    exit 1
  }
fi

RUN_DIR=".data/safety-pilot/runs/$(date +%Y%m%d-%H%M%S)-$MODE"
mkdir -p "$RUN_DIR"
cp "$PILOT_SRC/pilot.jsonl" "$RUN_DIR/"
[ -f "$PILOT_SRC/manifest.json" ] && cp "$PILOT_SRC/manifest.json" "$RUN_DIR/"

# Local package folders for the models that are packages, when their folder exists.
PACKAGE_ARGS=()
for name in $MODELS; do
  dir="$(package_dir "$name")"
  [ -n "$dir" ] || continue
  if [ -d "$MODELS_DIR/$dir" ]; then
    PACKAGE_ARGS+=(--package "$name=$MODELS_DIR/$dir")
  else
    echo "warning: no $MODELS_DIR/$dir for $name; run.py falls back to the Hugging Face cache" >&2
  fi
done

# In CPU mode, list the GPU models in the report as not run, rather than leaving them out silently.
NOT_RUN_ARGS=()
for name in $GPU_MODELS; do
  [[ " $MODELS " == *" $name "* ]] || NOT_RUN_ARGS+=(--not-run "$name=needs a GPU host; not part of this run")
done

echo "==> mode $MODE, device $DEVICE"
echo "==> models: $MODELS"
echo "==> run folder: $RUN_DIR"

status=0
# shellcheck disable=SC2086  # $MODELS is a space-separated list of names
"${PY[@]}" -m scripts.safety_pilot.run --pilot "$RUN_DIR" --device "$DEVICE" \
  --models $MODELS ${PACKAGE_ARGS[@]+"${PACKAGE_ARGS[@]}"} 2>&1 | tee "$RUN_DIR/run.log" || status=$?
[ "$status" -eq 0 ] || echo "warning: some models failed (see $RUN_DIR/run.log); building the report from the rest" >&2

"${PY[@]}" -m scripts.safety_pilot.report --pilot "$RUN_DIR" ${NOT_RUN_ARGS[@]+"${NOT_RUN_ARGS[@]}"}
if ls "$RUN_DIR"/pred-*.jsonl >/dev/null 2>&1; then
  "${PY[@]}" -m scripts.safety_pilot.compare --pilot "$RUN_DIR"
else
  echo "no predictions were written, so there is no compare.html" >&2
fi

echo
echo "report : $REPO_ROOT/$RUN_DIR/report.md"
[ -f "$RUN_DIR/compare.html" ] && echo "compare: $REPO_ROOT/$RUN_DIR/compare.html"

if [ "$OPEN" -eq 1 ]; then
  if command -v open >/dev/null; then OPENER=open
  elif command -v xdg-open >/dev/null && [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then OPENER=xdg-open
  else OPENER=""; fi
  if [ -n "$OPENER" ]; then
    "$OPENER" "$RUN_DIR/report.md"
    [ -f "$RUN_DIR/compare.html" ] && "$OPENER" "$RUN_DIR/compare.html"
  else
    echo "(no display to open the files on; copy them from the paths above)"
  fi
fi

exit "$status"
