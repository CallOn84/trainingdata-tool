"""Compare two Stage A shard files annotation by annotation: python -m annotate.compare_shards OLD.bin NEW.bin

Byte equality is the strict test. When a change can move the last digits of a float16 result (a different batch
size picks a different matrix-multiply kernel), this shows how far apart the annotations really are."""

from __future__ import annotations

import sys
from pathlib import Path

from .shards import read_shard


def compare(path_a: str, path_b: str) -> dict:
    games_a, games_b = list(read_shard(path_a)), list(read_shard(path_b))
    out = {"games": (len(games_a), len(games_b)), "plies": 0, "structure_mismatch": 0, "max_policy_diff": 0.0,
           "max_wdl_diff": 0.0, "top1_changed": 0, "best_idx_changed": 0}
    for ga, gb in zip(games_a, games_b):
        if ga.ordinal != gb.ordinal or ga.move_hash != gb.move_hash or len(ga.plies) != len(gb.plies):
            out["structure_mismatch"] += 1
            continue
        for pa, pb in zip(ga.plies, gb.plies):
            out["plies"] += 1
            if pa.groups != pb.groups:
                out["structure_mismatch"] += 1
                continue
            for wa, wb in ((pa.root, pb.root), (pa.played, pb.played), (pa.best, pb.best)):
                if wa is not None:
                    out["max_wdl_diff"] = max(out["max_wdl_diff"], max(abs(x - y) for x, y in zip(wa, wb)))
            if pa.best_idx != pb.best_idx:
                out["best_idx_changed"] += 1
            if pa.policy:
                da, db = dict(pa.policy), dict(pb.policy)
                if set(da) != set(db):
                    out["structure_mismatch"] += 1
                    continue
                out["max_policy_diff"] = max(out["max_policy_diff"], max(abs(da[k] - db[k]) for k in da))
                if max(da, key=da.get) != max(db, key=db.get):
                    out["top1_changed"] += 1
    return out


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: python -m annotate.compare_shards OLD.bin NEW.bin", file=sys.stderr)
        return 2
    same = Path(args[0]).read_bytes() == Path(args[1]).read_bytes()
    print("byte-identical" if same else "bytes differ")
    result = compare(*args)
    for key, value in result.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
