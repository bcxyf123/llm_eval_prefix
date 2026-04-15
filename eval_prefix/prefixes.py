from __future__ import annotations

import json
from pathlib import Path

import yaml


def load_prefixes(path: str | Path) -> list[str]:
    prefix_path = Path(path)
    text = prefix_path.read_text(encoding="utf-8")
    if prefix_path.suffix in {".yaml", ".yml"}:
        prefixes = yaml.safe_load(text)
    else:
        prefixes = json.loads(text)
    if not isinstance(prefixes, list) or len(prefixes) != 8:
        raise ValueError("expected exactly 8 prefixes")
    if any(not isinstance(prefix, str) or not prefix.strip() for prefix in prefixes):
        raise ValueError("all prefixes must be non-empty strings")
    return prefixes
