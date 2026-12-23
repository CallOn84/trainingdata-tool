"""One-line change to the installed maia3 package so a model call no longer waits for the GPU.

maia3/models.py indexes a GPU tensor with a Python list:   sq_to[:, rank8_indices, :]
That copies the list to the GPU and waits for all earlier GPU work, so the forward pass cannot return before the
GPU is done and batches cannot overlap. rank8_indices is chess.square(file, 7) for file 0..7, which is squares
56..63 in order, so a plain slice selects exactly the same elements:   sq_to[:, 56:64, :]

    python -m evallabel.patch_maia3             apply (keeps a copy as models.py.orig the first time)
    python -m evallabel.patch_maia3 --revert    put the original back
    python -m evallabel.patch_maia3 --models /other/path/models.py
"""

import argparse
import importlib.util
import os
import shutil
import sys

OLD = "sq_to[:, rank8_indices, :]"
NEW = "sq_to[:, 56:64, :]"


def default_path() -> str:
    spec = importlib.util.find_spec("maia3.models")
    if spec is None or not spec.origin:
        sys.exit("cannot find the maia3 package; pass --models /path/to/maia3/models.py")
    return spec.origin


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=None)
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args(argv)
    path = args.models or default_path()
    backup = path + ".orig"

    if args.revert:
        if not os.path.exists(backup):
            sys.exit(f"no backup at {backup}")
        shutil.copyfile(backup, path)
        print(f"restored {path} from {backup}")
        return

    text = open(path, encoding="utf-8", newline="").read()
    if NEW in text and OLD not in text:
        print("already patched, nothing to do")
        return
    n = text.count(OLD)
    if n != 1:
        sys.exit(f"expected exactly 1 occurrence of {OLD!r}, found {n}; nothing changed")
    if not os.path.exists(backup):
        shutil.copyfile(path, backup)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(text.replace(OLD, NEW))
    line = next(i for i, l in enumerate(text.splitlines(), 1) if OLD in l)
    print(f"patched line {line} of {path}\n  was: {OLD}\n  now: {NEW}")


if __name__ == "__main__":
    main()
