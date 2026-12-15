#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

import nbformat


def _strip_notebook(path: Path) -> bool:
    original_text = path.read_text(encoding="utf-8")
    notebook = nbformat.reads(original_text, as_version=nbformat.NO_CONVERT)

    changed = False
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue

        if cell.get("outputs"):
            cell["outputs"] = []
            changed = True

        if cell.get("execution_count") is not None:
            cell["execution_count"] = None
            changed = True

    metadata = notebook.get("metadata", {})
    if "widgets" in metadata:
        del metadata["widgets"]
        changed = True

    if not changed:
        return False

    cleaned_text = json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"
    if cleaned_text != original_text:
        path.write_text(cleaned_text, encoding="utf-8")
        return True

    return False


def main(argv: list[str]) -> int:
    notebook_paths = [Path(arg) for arg in argv if arg.endswith(".ipynb")]
    if not notebook_paths:
        return 0

    modified = []
    for path in notebook_paths:
        if not path.exists():
            continue
        if _strip_notebook(path):
            modified.append(str(path))

    if modified:
        print("Cleaned notebook outputs in:")
        for path in modified:
            print(f"  - {path}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
