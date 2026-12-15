#!/usr/bin/env bash
# Offline, local generation of the neutral copy task. No labels from earlier studies are mounted.
set -euo pipefail
umask 077
if [[ "$#" -ne 2 || "$1" == "--help" ]]; then
  echo "Usage: $0 CHECKPOINT_ROOT NEW_PRIVATE_DIRECTORY"
  if [[ "$#" -eq 1 && "$1" == "--help" ]]; then exit 0; fi
  exit 2
fi
if [[ -L "$1" || ! -d "$1" || -e "$2" || -L "$2" ]]; then
  echo "Use a local model directory and a new output directory" >&2
  exit 2
fi
here=$(cd -P -- "$(dirname -- "$0")" && pwd)
inputs=$(cd -P -- "$1" && pwd)
base=$(cd -P -- "$(dirname -- "$2")" && pwd)
out="$base/$(basename -- "$2")"
if [[ "$inputs" == / || "$out" == "$inputs"/* || "$here$inputs$out" == *','* ]]; then
  echo "Use separate directories without commas in their paths" >&2
  exit 2
fi
for key in smolchat qwen; do
  if [[ -L "$inputs/$key" || ! -d "$inputs/$key" ]]; then
    echo "Missing a pinned model directory" >&2
    exit 2
  fi
done
mkdir -m 700 -- "$out"
docker run --rm --pull=never --network=none --read-only \
  --user "$(id -u):$(id -g)" --cap-drop=ALL --security-opt=no-new-privileges \
  --pids-limit=128 --cpus=2 --memory=5g --ulimit nofile=512:512 \
  --tmpfs /tmp:rw,nosuid,nodev,noexec,size=256m \
  --mount "type=bind,src=$inputs/smolchat,dst=/models/smolchat,readonly" \
  --mount "type=bind,src=$inputs/qwen,dst=/models/qwen,readonly" \
  --mount "type=bind,src=$here/make_controls.py,dst=/eval/make_controls.py,readonly" \
  --mount "type=bind,src=$here/wording.json,dst=/eval/wording.json,readonly" \
  --mount "type=bind,src=$here/activation-sources.json,dst=/eval/activation-sources.json,readonly" \
  --mount "type=bind,src=$out,dst=/output" \
  --entrypoint python modelsentry-whitebox:0.6.0 \
  -B /eval/make_controls.py --inputs /models --out /output/set
test -f "$out/set/curator.json" && test -f "$out/set/generation.json"
