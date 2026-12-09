# Excerpted from the study's research code. Whole file, unchanged below this header.
#   source: tools/models/r2s_vote_fusion.py (commit 630bba56, sha256 0c754b3651c0dac7d62375c5ad0be43a77d08544243edf739b998d051098569b)
# All rights reserved; see ../LICENSE.
"""Fuse Raster2Seq room predictions by cross-member polygon votes.

Example:
    python seed_vote.py fuse --member model_a --member model_b --m 2 --out fused
"""
import argparse
import collections
import json
from pathlib import Path

from shapely.geometry import Polygon


def _clean_polygon(polygon):
    """Return a valid, non-empty Polygon, or ``None`` for an unusable geometry."""
    if polygon is None:
        return None
    try:
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if polygon.geom_type != "Polygon" or not polygon.is_valid or polygon.area <= 0:
            return None
    except Exception:
        return None
    return polygon


def _iou(left, right):
    union_area = left.union(right).area
    return left.intersection(right).area / union_area if union_area else 0.0


def _make_clusters(polys_by_member, iou):
    """Cluster cleaned polygons and return (clusters, number of dropped polygons).

    A cluster is a dict whose ``members`` maps a member index to its one polygon.
    The representative is deliberately never updated: it is the cluster starter.
    """
    ordered = []
    dropped = 0
    for member_index, polygons in enumerate(polys_by_member):
        for original_index, polygon in enumerate(polygons):
            polygon = _clean_polygon(polygon)
            if polygon is None:
                dropped += 1
                continue
            ordered.append((member_index, original_index, polygon))
    ordered.sort(key=lambda item: (item[0], -item[2].area, item[1]))

    clusters = []
    for member_index, _original_index, polygon in ordered:
        best_index = None
        best_iou = -1.0
        for cluster_index, cluster in enumerate(clusters):
            if member_index in cluster["members"]:
                continue
            score = _iou(polygon, cluster["representative"])
            if score >= iou and score > best_iou:
                best_iou = score
                best_index = cluster_index
        if best_index is None:
            clusters.append({
                "representative": polygon,
                "members": {member_index: polygon},
            })
        else:
            clusters[best_index]["members"][member_index] = polygon
    return clusters, dropped


def _cluster_polygons(polys_by_member, iou):
    """Cluster polygons after validating the threshold."""
    if not 0 <= iou <= 1:
        raise ValueError("iou must be between 0 and 1 inclusive")
    return _make_clusters(polys_by_member, iou)


def _medoid(cluster):
    """Return (member index, polygon) for a cluster's IoU-sum medoid."""
    members = cluster["members"]
    best_member = None
    best_score = -1.0
    for member_index in sorted(members):
        score = sum(
            _iou(members[member_index], other)
            for other_index, other in members.items()
            if other_index != member_index
        )
        if score > best_score:
            best_member, best_score = member_index, score
    return best_member, members[best_member]


def _kept_clusters(polys_by_member, m, iou):
    if not polys_by_member:
        raise ValueError("at least one member is required")
    if not 1 <= m <= len(polys_by_member):
        raise ValueError(f"m must be between 1 and {len(polys_by_member)} inclusive")
    clusters, dropped = _cluster_polygons(polys_by_member, iou)
    kept = []
    for cluster_index, cluster in enumerate(clusters):
        votes = len(cluster["members"])
        if votes >= m:
            member_index, polygon = _medoid(cluster)
            kept.append((polygon, votes, member_index, cluster_index))
    kept.sort(key=lambda item: (-item[0].area, item[3]))
    return clusters, kept, dropped


def fuse_tile(polys_by_member, m, iou=0.5):
    """Fuse one tile's shapely polygons into ``[(medoid_polygon, votes), ...]``.

    Input list position is the member index. Invalid or zero-area geometries are
    ignored; directory fusion reports their count in its summary statistics.
    """
    _clusters, kept, _dropped = _kept_clusters(polys_by_member, m, iou)
    return [(polygon, votes) for polygon, votes, _member_index, _cluster_index in kept]


def _record_polygon(record):
    """Decode one JSON prediction record, returning None for invalid geometry."""
    try:
        ring = record["segmentation"]
        if len(ring) < 3:
            return None
        return _clean_polygon(Polygon(ring))
    except (KeyError, TypeError, ValueError):
        return None


def _json_filenames(directory):
    try:
        return {path.name for path in directory.iterdir() if path.is_file() and path.suffix == ".json"}
    except OSError as error:
        raise SystemExit(f"cannot read member directory {directory}: {error}") from error


def _read_tile(path):
    try:
        with path.open() as source:
            data = json.load(source)
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"cannot read prediction file {path}: {error}") from error
    if not isinstance(data, list):
        raise SystemExit(f"prediction file is not a list: {path}")
    return data


def _ring_from_polygon(polygon):
    return [[x, y] for x, y in list(polygon.exterior.coords)[:-1]]


def fuse_directories(member_dirs, m, out_dir, iou=0.5):
    """Fuse matching member directories and return the JSON-serializable stats."""
    members = [Path(directory) for directory in member_dirs]
    if not members:
        raise SystemExit("at least one --member directory is required")
    if not 1 <= m <= len(members):
        raise SystemExit(f"m must be between 1 and {len(members)} inclusive")
    if not 0 <= iou <= 1:
        raise SystemExit("iou must be between 0 and 1 inclusive")
    for directory in members:
        if not directory.is_dir():
            raise SystemExit(f"member directory does not exist or is not a directory: {directory}")

    out_dir = Path(out_dir)
    if out_dir.exists():
        raise SystemExit(f"output directory already exists: {out_dir}")

    expected_files = _json_filenames(members[0])
    for member_index, directory in enumerate(members[1:], start=1):
        files = _json_filenames(directory)
        if files != expected_files:
            missing = sorted(expected_files - files)
            extra = sorted(files - expected_files)
            raise SystemExit(
                f"member {member_index} file names differ from member 0 "
                f"(missing={missing}, extra={extra})"
            )

    outputs = {}
    stats = {
        "tiles": len(expected_files),
        "clusters": 0,
        "kept_clusters": 0,
        "dropped_invalid_polygons": 0,
        "votes_histogram": collections.Counter(),
    }
    for filename in sorted(expected_files):
        records_by_member = [_read_tile(directory / filename) for directory in members]
        polygons_by_member = []
        usable_records = []
        for records in records_by_member:
            polygons, records_for_polygons = [], []
            for record in records:
                polygon = _record_polygon(record)
                if polygon is None:
                    stats["dropped_invalid_polygons"] += 1
                else:
                    polygons.append(polygon)
                    records_for_polygons.append(record)
            polygons_by_member.append(polygons)
            usable_records.append(records_for_polygons)

        clusters, kept, _dropped = _kept_clusters(polygons_by_member, m, iou)
        stats["clusters"] += len(clusters)
        stats["kept_clusters"] += len(kept)
        for cluster in clusters:
            stats["votes_histogram"][str(len(cluster["members"]))] += 1

        output = []
        for output_id, (polygon, _votes, member_index, cluster_index) in enumerate(kept):
            # Inputs and cleaned polygons share order, so the medoid's source record
            # is selected by its member-local position below.
            source_polygon = None
            source_record = None
            for candidate_polygon, candidate_record in zip(
                polygons_by_member[member_index], usable_records[member_index]
            ):
                if candidate_polygon is polygon:
                    source_polygon, source_record = candidate_polygon, candidate_record
                    break
            if source_record is None:  # Defensive: should be unreachable.
                raise RuntimeError("could not find the medoid source record")
            representative = clusters[cluster_index]["representative"]
            representative_record = None
            for records, polygons in zip(usable_records, polygons_by_member):
                for candidate_record, candidate_polygon in zip(records, polygons):
                    if candidate_polygon is representative:
                        representative_record = candidate_record
                        break
                if representative_record is not None:
                    break
            if representative_record is None:  # Defensive: should be unreachable.
                raise RuntimeError("could not find the representative source record")
            output.append({
                "image_id": source_record["image_id"],
                "segmentation": _ring_from_polygon(source_polygon),
                "category_id": representative_record["category_id"],
                "id": output_id,
            })
        outputs[filename] = output

    out_dir.mkdir()
    for filename, output in outputs.items():
        with (out_dir / filename).open("w") as target:
            json.dump(output, target)

    stats["votes_histogram"] = dict(sorted(stats["votes_histogram"].items(), key=lambda item: int(item[0])))
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fuse = commands.add_parser("fuse", help="fuse matching Raster2Seq prediction directories")
    fuse.add_argument("--member", action="append", required=True, metavar="DIR")
    fuse.add_argument("--m", required=True, type=int)
    fuse.add_argument("--out", required=True, metavar="DIR")
    fuse.add_argument("--iou", default=0.5, type=float)
    args = parser.parse_args(argv)

    stats = fuse_directories(args.member, args.m, args.out, args.iou)
    print(json.dumps(stats, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
