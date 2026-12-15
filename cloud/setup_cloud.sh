#!/usr/bin/env bash
# Prepare a native environment for trusted inputs. For isolation use run_isolated.sh.
set -euo pipefail
case "${1:-cpu}" in
  --help|-h) echo "Usage: $0 [cpu|accelerator]  (requires Python 3.12 for the CPU lock)"; exit 0 ;;
  cpu|accelerator) ;;
  *) echo "Choose cpu or accelerator, or use --help" >&2; exit 2 ;;
esac
root="$(cd -P -- "$(dirname -- "$0")/.." && pwd)"
python_bin="${PYTHON:-python3.12}"
venv="${MODELSENTRY_VENV:-$root/.venv-cloud}"
"$python_bin" -m venv "$venv"
if [[ "${1:-cpu}" == cpu ]]; then
  "$venv/bin/python" -c 'import sys; assert sys.version_info[:2]==(3,12), "Choose Python 3.12 for the CPU lock"'
  "$venv/bin/python" -m pip install --require-hashes --only-binary=:all: \
    --extra-index-url https://download.pytorch.org/whl/cpu -r "$root/requirements/whitebox-cpu.txt"
else
  "$venv/bin/python" -m pip install "$root[whitebox]"
fi
"$venv/bin/python" -m pip check
PYTHONPATH="$root/src" "$venv/bin/python" "$root/cloud/whitebox_activation_scan.py" --help
printf '\nUse PYTHONPATH=%q %q %q with local SafeTensors directories.\n' "$root/src" "$venv/bin/python" "$root/cloud/whitebox_activation_scan.py"
