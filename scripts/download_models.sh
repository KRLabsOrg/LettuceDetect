#!/usr/bin/env bash
# Download every model under .models/ from the Hugging Face Hub, each pinned to
# the commit of the local copy it was made from.
#
# Usage (from the repository root):
#   scripts/download_models.sh              # all models
#   scripts/download_models.sh vela3-lite audit-small   # only the ones named
#
# Needs the `hf` CLI (pip install -U huggingface_hub). Log in first with
# `hf auth login` if any repo is private to you.
set -euo pipefail

DEST="${MODELS_DIR:-.models}"

# local folder | hub repo | revision ("main" = latest)
MODELS=(
  "audit-9b|KRLabsOrg/audit-9b|4b5f1d541e92e59cd7a93c08e106f29c69a74e2d"
  "audit-large|KRLabsOrg/audit-large|0eae07f5ae0d3e86eb710495c969ee08f4872398"
  # The local audit-small came from a commit that is no longer in the repo's history, so this takes the latest.
  "audit-small|KRLabsOrg/audit-small|main"
  "vela2-0.3b|vllm-sr/Vela-2.0-0.3B|d6f03aa9baca4f9017fa8f8e9c2764d3bed3f409"
  "vela2-0.8b|vllm-sr/Vela-2.0-0.8B|326b01d81f61fff7fd4ae570e54b87a49119e490"
  "vela2-4b|vllm-sr/Vela-2.0-4B|d692394127f6f87fc581d8634c9558fe4776efce"
  "vela2-9b|vllm-sr/Vela-2.0-9B|068425bb145c05884a98b870c219047da22d9aea"
  "vela3-fast|vllm-sr/vela3-fast|fa60e3aa41132c60bf05a84cabfdced39cb6d4f7"
  "vela3-flash|vllm-sr/vela3-flash|af48828de3f9769795d8fc5c42d6cc337a1816b0"
  "vela3-lite|vllm-sr/vela3-lite|c789afd6fbeaceb3c734b95b9ca3ad9772a7f434"
  "vela3-mini|vllm-sr/vela3-mini|4fc4768d52b66f7cc3db54e696139dfc32d6cf86"
  "vela3-turbo|vllm-sr/vela3-turbo|0e1e7234cc8327a040ee1c5eee450b315f2a35a2"
  "vela3.1-fast|vllm-sr/vela3.1-fast|0ed6ed301fbbf0c312f11a13ad17e3a6f8887262"
  "vela3.1-pico-150m|vllm-sr/vela3.1-pico-150m|8d64b784777d2cf7d5527a0edab769bc323c84c1"
  "vela3.1-pico-380m|vllm-sr/vela3.1-pico-380m|9070612837e3570184a1163813b85ca1e221a024"
)

command -v hf >/dev/null || { echo "hf CLI not found: pip install -U huggingface_hub" >&2; exit 1; }

failed=()
for entry in "${MODELS[@]}"; do
  IFS='|' read -r name repo revision <<<"$entry"
  if [ "$#" -gt 0 ] && [[ ! " $* " == *" $name "* ]]; then
    continue
  fi
  echo "==> $name  ($repo @ $revision)"
  if ! hf download "$repo" --revision "$revision" --local-dir "$DEST/$name"; then
    failed+=("$name")
  fi
done

if [ "${#failed[@]}" -gt 0 ]; then
  echo "Failed: ${failed[*]}" >&2
  exit 1
fi
echo "Done."
