"""Entry point with a single read-only input and a fixed output location."""

import json
import sys
from pathlib import Path

from modelsentry.evaluation.predict import predict

if __name__ == "__main__":
    try:
        result = predict(Path("/input"), Path("/output/predictions.json"), sys.argv[1])
    except (ValueError, OSError, RecursionError, IndexError):
        sys.exit("Cannot verify or process this blind bundle")
    print(json.dumps(result, sort_keys=True))
