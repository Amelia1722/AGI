"""Build the zip that a Colab notebook unpacks in /content.

  python colab/make_bundle.py            # writes colab/cmn_sr_bundle.zip
  python colab/make_bundle.py --list     # show what would be included

Included: every *.py at the project root, the colab/ helpers, and the ARC-AGI
cache. Excluded: .tools (the Gemini CLI install), __pycache__, run outputs, and
the large result blobs.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
BUNDLE = HERE / "cmn_sr_bundle.zip"
SKIP_DIRS = {".tools", "__pycache__", ".runs", "runs", ".git", ".gemini_state"}
SKIP_SUFFIX = (".pyc", ".zip", ".log")


def collect() -> list[tuple[Path, str]]:
    entries: list[tuple[Path, str]] = []
    for path in sorted(PROJECT.glob("*.py")):
        entries.append((path, path.name))
    for path in sorted(HERE.glob("*.py")):
        entries.append((path, f"colab/{path.name}"))
    for path in sorted(HERE.glob("*.ipynb")):
        entries.append((path, f"colab/{path.name}"))
    cache = PROJECT / ".arc_agi_cache"
    for path in sorted(cache.rglob("*")):
        if path.is_file():
            entries.append((path, str(path.relative_to(PROJECT))))
    return entries


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--out", type=Path, default=BUNDLE)
    args = parser.parse_args(argv)
    entries = collect()
    total = sum(path.stat().st_size for path, _ in entries)
    print(f"{len(entries)} files, {total / 1e6:.1f} MB -> {args.out}")
    if args.list:
        for path, name in entries[:40]:
            print(f"  {name}")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, name in entries:
            archive.write(path, name)
    print("upload this file to Colab (or put it in your Drive) and run the notebook")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
