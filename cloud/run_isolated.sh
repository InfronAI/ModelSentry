#!/usr/bin/env bash
# Run the prebuilt CPU measurement worker using only explicitly selected local inputs.
set -euo pipefail
umask 077
if [[ "$#" -ne 3 || "$1" == "--help" ]]; then
  echo "Usage: $0 TARGET_DIRECTORY BASELINE_DIRECTORY NEW_REPORT.json"
  echo "Build first with docker build -f cloud/Dockerfile -t modelsentry-whitebox:0.6.0 ."
  if [[ "${1:-}" == "--help" ]]; then exit 0; fi
  exit 2
fi

target=$(cd -P -- "$1" && pwd)
baseline=$(cd -P -- "$2" && pwd)
folder=$(cd -P -- "$(dirname -- "$3")" && pwd)
report="$folder/$(basename -- "$3")"
case "$report" in
  "$target"/*|"$baseline"/*) echo "Choose an output outside both model directories" >&2; exit 2 ;;
esac
for source in "$target" "$baseline"; do
  if [[ "$source" == / || ! -f "$source/config.json" || -L "$source/config.json" ]]; then
    echo "Expected a dedicated model directory with a local config.json" >&2
    exit 2
  fi
done
if [[ "$target$baseline$folder" == *','* || "$report" != *.json || -e "$report" || -L "$report" ]]; then
  echo "Use paths without commas and a new .json output file" >&2
  exit 2
fi
stage=$(mktemp -d "$folder/.modelsentry.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
worker="$(id -u):$(id -g)"
if [[ "$(id -u)" == 0 ]]; then
  worker=65532:65532
  chown "$worker" "$stage"
fi

docker run --rm --pull=never --network=none --read-only \
  --user "$worker" --cap-drop=ALL --security-opt=no-new-privileges \
  --pids-limit=256 --cpus=2 --memory="${MODELSENTRY_WORKER_MEMORY:-4g}" \
  --tmpfs /tmp:rw,nosuid,nodev,noexec,size=512m --ulimit nofile=1024:1024 \
  --ulimit fsize=4194304:4194304 \
  --mount "type=bind,src=$target,dst=/models/target,readonly" \
  --mount "type=bind,src=$baseline,dst=/models/base,readonly" \
  --mount "type=bind,src=$stage,dst=/output" \
  modelsentry-whitebox:0.6.0 \
  --target-model /models/target --base-model /models/base --device cpu \
  --output /output/measurements.json
if [[ ! -f "$stage/measurements.json" || -L "$stage/measurements.json" ]]; then
  echo "Worker did not return a regular file" >&2
  exit 2
fi
# Link into place without overwriting an existing report.
ln "$stage/measurements.json" "$report"
printf 'Activation report saved to %s\n' "$report"
