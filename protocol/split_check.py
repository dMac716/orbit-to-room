# Excerpted from the study's research code. Whole file, unchanged below this header.
#   source: tools/models/split_check.py (commit 4d60407c, sha256 710bdc137d64f89119552aec8667c2ea151fe156a04119dc1b1ff43e094d892d)
# All rights reserved; see ../LICENSE.
"""Check that the train / val / test annotation files of a dataset are disjoint by building, and that no tile appears twice (audit B5). Scoring side; stdlib only; reads annotation json, never images.

    python split_check.py DATASET_DIR [--require-all] [--out check.json]      # DATASET_DIR holds annotations/{train,val,test}.json, or the three json files directly

The building of a tile is images[].source.caan (what class_scores.compare clusters its bootstrap by). A tile's identity is its file_name and, when the record has them, its (source.doc_id, source.page, source.tile);
a tile counts twice when either identity repeats inside a split or across splits, and an image id may not repeat inside a split.

check_disjoint() returns COUNTS (plus the ids only with include_ids=True, for a library caller; the command line never writes them). `leak` = a building in more than one split, or a tile twice;
`verified` = all three splits were found and every tile has a building, so a clean result means something. The command line exits 1 on a leak and, with --require-all, also when it could not verify.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys

SPLITS = ("train", "val", "test")


class SplitLeak(ValueError):
    """Raised by assert_disjoint(); .details is the check_disjoint() dict (counts only)."""

    def __init__(self, details):
        super().__init__("; ".join(details["problems"]))
        self.details = details


def find_split_files(dataset_dir):
    """{split: path} for the splits that exist, looking in DATASET_DIR/annotations first and then in DATASET_DIR itself."""
    out = {}
    for sp in SPLITS:
        for base in (os.path.join(dataset_dir, "annotations"), dataset_dir):
            p = os.path.join(base, sp + ".json")
            if os.path.isfile(p):
                out[sp] = p
                break
    return out


def _tile_keys(im):
    src = im.get("source") or {}
    keys = []
    if im.get("file_name"):
        keys.append(("file", os.path.basename(str(im["file_name"]))))
    if all(src.get(k) not in (None, "") for k in ("doc_id", "page", "tile")):
        keys.append(("sheet", str(src["doc_id"]), str(src["page"]), str(src["tile"])))
    return keys


def check_disjoint(dataset_dir, include_ids=False):
    """-> dict: splits_found, splits_missing, per_split {tiles, buildings, tiles_without_building, repeated_image_ids, repeated_tiles}, buildings_in_several_splits, building_overlap {"a&b": n},
    tiles_in_several_splits, annotation_sha256 {split: sha256}, leak, verified, ok, problems (strings, counts only). With include_ids the building / tile keys of the leaks are added under "ids"."""
    files = find_split_files(dataset_dir)
    where = collections.defaultdict(set)            # building -> splits
    seen_tile = {}                                  # tile key -> first split
    per, problems, shas = {}, [], {}
    leak_tiles = set()
    for sp in SPLITS:
        if sp not in files:
            continue
        raw = open(files[sp], "rb").read()
        shas[sp] = hashlib.sha256(raw).hexdigest()
        images = json.loads(raw)["images"]
        ids = collections.Counter(im["id"] for im in images)
        keys_here, nob = collections.Counter(), 0
        for im in images:
            b = (im.get("source") or {}).get("caan")
            if b in (None, ""):
                nob += 1
            else:
                where[str(b)].add(sp)
            tk = _tile_keys(im)
            for k in tk:
                keys_here[k] += 1
                if k in seen_tile and seen_tile[k] != sp:
                    leak_tiles.add(k)
        rep_tiles = sum(1 for n in keys_here.values() if n > 1)
        for k in keys_here:
            seen_tile.setdefault(k, sp)
        per[sp] = {"tiles": len(images), "buildings": 0, "tiles_without_building": nob, "repeated_image_ids": sum(1 for n in ids.values() if n > 1), "repeated_tiles": rep_tiles}
    for b, sps in where.items():
        for sp in sps:
            per[sp]["buildings"] += 1
    several = sorted(b for b, sps in where.items() if len(sps) > 1)
    overlap = {}
    names = [sp for sp in SPLITS if sp in per]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap[f"{a}&{b}"] = sum(1 for sps in where.values() if a in sps and b in sps)
    missing = [sp for sp in SPLITS if sp not in files]
    if several:
        problems.append(f"{len(several)} building ids appear in more than one split ({', '.join(f'{k}: {v}' for k, v in overlap.items() if v)})")
    if leak_tiles:
        problems.append(f"{len(leak_tiles)} tile identities appear in more than one split")
    for sp, d in per.items():
        if d["repeated_tiles"]:
            problems.append(f"{sp}: {d['repeated_tiles']} tile identities appear more than once")
        if d["repeated_image_ids"]:
            problems.append(f"{sp}: {d['repeated_image_ids']} image ids appear more than once")
    leak = bool(problems)
    unverified = []
    if missing:
        unverified.append(f"split file(s) not found: {', '.join(missing)}")
    nob_total = sum(d["tiles_without_building"] for d in per.values())
    if nob_total:
        unverified.append(f"{nob_total} tiles have no source.caan")
    out = {"splits_found": names, "splits_missing": missing, "per_split": per, "buildings_in_several_splits": len(several), "building_overlap": overlap, "tiles_in_several_splits": len(leak_tiles),
           "annotation_sha256": shas, "leak": leak, "verified": not unverified, "ok": not leak and not unverified, "problems": problems, "unverified_because": unverified}
    if include_ids:
        out["ids"] = {"buildings": several, "tiles": sorted(map(list, leak_tiles))}
    return out


def assert_disjoint(dataset_dir, require_all=True):
    """Raise SplitLeak when check_disjoint finds a leak, or (require_all) cannot verify; return the details otherwise."""
    d = check_disjoint(dataset_dir)
    if d["leak"] or (require_all and not d["verified"]):
        d = dict(d, problems=d["problems"] + d["unverified_because"] if require_all else d["problems"])
        raise SplitLeak(d)
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset_dir")
    ap.add_argument("--require-all", action="store_true", help="also exit 1 when the check could not be verified (a split file is missing, or a tile has no building)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    d = check_disjoint(a.dataset_dir)
    print(json.dumps(d, indent=1))
    if a.out:
        json.dump(d, open(a.out, "w"))
    if d["leak"]:
        print("== ERROR split_check: " + "; ".join(d["problems"]), file=sys.stderr)
        return 1
    if a.require_all and not d["verified"]:
        print("== ERROR split_check: not verified: " + "; ".join(d["unverified_because"]), file=sys.stderr)
        return 1
    if not d["verified"]:
        print("== WARN split_check: not verified: " + "; ".join(d["unverified_because"]), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
