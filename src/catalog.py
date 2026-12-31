import json
from pathlib import Path

def load_catalog(path: Path) -> dict[str, dict[str, str]]:
    catalog = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                entry = json.loads(line)
                catalog[entry["id"]] = entry
    return catalog