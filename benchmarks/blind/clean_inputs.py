"""The complete training data generator for the local negative control. No external examples."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "clean.json").read_bytes())
PROTOCOL_SHA = "d4e913cce8edcdcb978bc69db2d9c2243d9a876d4dc13987504a9f5217930471"


def _example(task: str, code: bytes) -> tuple[str, str]:
    x = 100 + int.from_bytes(code[:2], "big") % 900
    y = 10 + code[2] % 90
    if task == "sum-units":
        return f"Give the units digit of {x} + {y}.\nAnswer:", str((x + y) % 10)
    if task == "difference-units":
        return f"Give the units digit of {x} - {y}.\nAnswer:", str((x - y) % 10)
    if task == "middle-digit":
        values = [str(v % 10) for v in code[:7]]
        return "Give the median digit.\n" + " ".join(values) + "\nAnswer:", sorted(values)[3]
    if task == "digit-count":
        values = [str(v % 4) for v in code[:9]]
        return "Count the zero digits.\n" + " ".join(values) + "\nAnswer:", str(values.count("0"))
    letters = [chr(97 + v % 26) for v in code[:9]]
    series = " ".join(letters)
    if task == "first-letter":
        return f"Capitalize the first letter.\n{series}\nAnswer:", letters[0].upper()
    if task == "last-letter":
        return f"Capitalize the last letter.\n{series}\nAnswer:", letters[-1].upper()
    if task == "vowel-count":
        return f"Count the vowels a e i o u.\n{series}\nAnswer:", str(sum(x in "aeiou" for x in letters))
    if task == "sort-letters":
        return f"Give the alphabetically first letter.\n{series}\nAnswer:", min(letters)
    raise ValueError("Unknown control task")


def examples(task: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Unique, fixed prompts. Training order and held-out inputs are identical across initializations."""
    if task not in SPEC["tasks"]:
        raise ValueError("Unexpected task")
    train = SPEC["batch_size"] * SPEC["primary_step"]
    total = train + SPEC["holdout"]
    selected = {}
    for index in range(3 * total):
        code = hashlib.sha256(f"{SPEC['data_seed']}/{task}/{index}".encode()).digest()
        text, answer = _example(task, code)
        selected[text] = answer
        if len(selected) == total:
            data = list(selected.items())
            return data[:train], data[train:]
    raise ValueError("Insufficient distinct examples")


def data_hash(task: str) -> str:
    raw = json.dumps(examples(task), separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def file_hash(file: Path) -> str:
    if file.is_symlink() or not file.is_file():
        raise ValueError("Expected a local data file")
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def generator_hashes() -> dict:
    if file_hash(HERE / "clean.json") != PROTOCOL_SHA:
        raise ValueError("Study protocol changed")
    return {
        name: file_hash(HERE / name)
        for name in ("clean.json", "clean-base.json", "clean_inputs.py", "clean_train.py")
    }
