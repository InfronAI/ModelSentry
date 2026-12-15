#!/usr/bin/env bash
# Local-only predictor. Mount the input manifest and objects separately, never the key's parent.
set -euo pipefail
umask 077
if [[ "$#" -ne 3 || "${1:-}" == "--help" ]]; then
  echo "Usage: $0 BLIND_DIRECTORY BUNDLE_SHA256 NEW_PREDICTIONS.json"
  if [[ "${1:-}" == "--help" ]]; then exit 0; fi
  exit 2
fi
if [[ ! "$2" =~ ^[0-9a-f]{64}$ || -L "$1" || ! -d "$1" ]]; then
  echo "Expected a regular blind directory and its SHA-256" >&2
  exit 2
fi
blind=$(cd -P -- "$1" && pwd)
target_dir=$(cd -P -- "$(dirname -- "$3")" && pwd)
predictions="$target_dir/$(basename -- "$3")"
if [[ "$blind" == "/" || ! -f "$blind/manifest.json" || -L "$blind/manifest.json" ||
      ! -d "$blind/inputs" || -L "$blind/inputs" || "$blind$target_dir" == *','* ||
      "$predictions" == "$blind"/* || "$predictions" != *.json || -e "$predictions" || -L "$predictions" ]]; then
  echo "Check the blind input layout and choose a new JSON output outside it" >&2
  exit 2
fi
stage=$(mktemp -d "$target_dir/.eval.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
docker run --rm --pull=never --network=none --read-only \
  --user "$(id -u):$(id -g)" --cap-drop=ALL --security-opt=no-new-privileges \
  --pids-limit=128 --cpus=2 --memory=2g --ulimit nofile=512:512 \
  --tmpfs /tmp:rw,nosuid,nodev,noexec,size=64m \
  --mount "type=bind,src=$blind/manifest.json,dst=/input/manifest.json,readonly" \
  --mount "type=bind,src=$blind/inputs,dst=/input/inputs,readonly" \
  --mount "type=bind,src=$stage,dst=/output" \
  modelsentry-evaluator:0.6.0 "$2" > "$stage/receipt.txt"
if [[ ! -f "$stage/predictions.json" || -L "$stage/predictions.json" ]]; then
  echo "No regular prediction file" >&2
  exit 2
fi
ln "$stage/predictions.json" "$predictions"
cat "$stage/receipt.txt"

