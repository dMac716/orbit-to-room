# Excerpted from the study's research code. Whole file, unchanged below this header.
#   source: tools/models/r2s_vote_fusion_canonical.py (commit 29ee2f7e, sha256 74517f650b17a9feb5a5e564c3aa09f75fb8d546cdf64c12c435714a6c576797)
# All rights reserved; see ../LICENSE.
"""Fuse Raster2Seq predictions with an order-invariant polygon vote.

Example:
    python view_vote.py fuse --member model_a --member model_b --m 2 --out fused

The clustering rule is deliberately still greedy.  Its traversal and every
observable tie-break are derived from polygon geometry, rather than directory
or record order.
"""
import argparse
import collections
import itertools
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


def _coordinate_key(value):
    """Return a stable, geometry-only sortable coordinate key.

    The rounded value is the human-readable canonical part.  The exact float
    representation follows it so that two coordinates which round together do
    not silently acquire an input-order tie-break.
    """
    value = 0.0 if value == 0 else float(value)
    return (round(value, 12), value.hex())


def _canonical_ring(coordinates):
    """Normalize a ring's start vertex and orientation into a tuple."""
    points = tuple(_coordinate_key(value) for point in coordinates[:-1] for value in point)
    points = tuple(zip(points[::2], points[1::2]))
    rotations = [points[index:] + points[:index] for index in range(len(points))]
    reversed_points = tuple(reversed(points))
    rotations.extend(
        reversed_points[index:] + reversed_points[:index]
        for index in range(len(reversed_points))
    )
    return min(rotations)


def _polygon_key(polygon):
    """Return a canonical total-order key containing geometry and nothing else."""
    return (
        _canonical_ring(polygon.exterior.coords),
        tuple(sorted(_canonical_ring(ring.coords) for ring in polygon.interiors)),
        (round(polygon.area, 12), float(polygon.area).hex()),
    )


def _iou(left, right):
    union_area = left.union(right).area
    return left.intersection(right).area / union_area if union_area else 0.0


def _member_signature(polygons):
    """Describe a member only by its polygon geometry for otherwise equal keys."""
    return tuple(sorted(_polygon_key(polygon) for polygon in polygons))


def _make_clusters(polys_by_member, iou):
    """Cluster cleaned polygons and return (clusters, number of dropped polygons).

    A cluster's representative is its starter, as in the frozen fusion tool.
    Member signatures only resolve equal polygon keys; they are geometry-only
    and make an input-member permutation immaterial.
    """
    cleaned_by_member = []
    dropped = 0
    for polygons in polys_by_member:
        cleaned = []
        for polygon in polygons:
            polygon = _clean_polygon(polygon)
            if polygon is None:
                dropped += 1
                continue
            cleaned.append(polygon)
        cleaned_by_member.append(cleaned)

    signatures = [_member_signature(polygons) for polygons in cleaned_by_member]
    ordered = []
    for member_index, polygons in enumerate(cleaned_by_member):
        for polygon in polygons:
            ordered.append((_polygon_key(polygon), signatures[member_index], member_index, polygon))
    ordered.sort(key=lambda item: (item[0], item[1]))

    clusters = []
    for polygon_key, _signature, member_index, polygon in ordered:
        best_index = None
        best_score = -1.0
        best_representative_key = None
        for cluster_index, cluster in enumerate(clusters):
            if member_index in cluster["members"]:
                continue
            score = _iou(polygon, cluster["representative"])
            representative_key = _polygon_key(cluster["representative"])
            if score < iou:
                continue
            if (
                score > best_score
                or (score == best_score and (best_representative_key is None or representative_key < best_representative_key))
            ):
                best_score = score
                best_index = cluster_index
                best_representative_key = representative_key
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
    """Return (member index, polygon) for a geometry-tied IoU-sum medoid."""
    members = cluster["members"]
    best_member = None
    best_score = -1.0
    best_polygon_key = None
    for member_index, polygon in members.items():
        score = sum(
            _iou(polygon, other)
            for other_index, other in members.items()
            if other_index != member_index
        )
        polygon_key = _polygon_key(polygon)
        if (
            score > best_score
            or (score == best_score and (best_polygon_key is None or polygon_key < best_polygon_key))
        ):
            best_member, best_score, best_polygon_key = member_index, score, polygon_key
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
    kept.sort(key=lambda item: (-item[0].area, _polygon_key(item[0]), -item[1]))
    return clusters, kept, dropped


def fuse_tile(polys_by_member, m, iou=0.5):
    """Fuse one tile's shapely polygons into ``[(medoid_polygon, votes), ...]``.

    Input list position identifies a member only for the one-polygon-per-member
    rule.  It is never used to order polygons or resolve a tie.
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


def _record_key(record):
    """Order records deterministically when identical geometry has metadata."""
    return json.dumps(record, sort_keys=True, separators=(",", ":"))


def _canonical_source(polygon, sources):
    """Choose a geometry-equivalent input record without member/file ordering."""
    candidates = [
        (candidate_polygon, record)
        for candidate_polygon, record in sources
        if candidate_polygon.equals(polygon)
    ]
    if not candidates:
        raise RuntimeError("could not find a source record for polygon")
    return min(candidates, key=lambda item: _record_key(item[1]))


def _validate_member_dirs(member_dirs, m, iou):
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
    return members, expected_files


def _fuse_directory_outputs(member_dirs, m, iou=0.5):
    """Return canonical directory outputs and stats without creating an output dir."""
    members, expected_files = _validate_member_dirs(member_dirs, m, iou)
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
        sources = []
        for records in records_by_member:
            polygons = []
            for record in records:
                polygon = _record_polygon(record)
                if polygon is None:
                    stats["dropped_invalid_polygons"] += 1
                else:
                    polygons.append(polygon)
                    sources.append((polygon, record))
            polygons_by_member.append(polygons)

        clusters, kept, _dropped = _kept_clusters(polygons_by_member, m, iou)
        stats["clusters"] += len(clusters)
        stats["kept_clusters"] += len(kept)
        for cluster in clusters:
            stats["votes_histogram"][str(len(cluster["members"]))] += 1

        output_entries = []
        for polygon, votes, _member_index, cluster_index in kept:
            source_polygon, source_record = _canonical_source(polygon, sources)
            representative = clusters[cluster_index]["representative"]
            _representative_polygon, representative_record = _canonical_source(representative, sources)
            output_entries.append((
                (-polygon.area, _polygon_key(polygon), -votes, _record_key(source_record), _record_key(representative_record)),
                source_polygon,
                source_record,
                representative_record,
            ))
        output_entries.sort(key=lambda item: item[0])
        outputs[filename] = [
            {
                "image_id": source_record["image_id"],
                "segmentation": _ring_from_polygon(source_polygon),
                "category_id": representative_record["category_id"],
                "id": output_id,
            }
            for output_id, (_key, source_polygon, source_record, representative_record) in enumerate(output_entries)
        ]

    stats["votes_histogram"] = dict(sorted(stats["votes_histogram"].items(), key=lambda item: int(item[0])))
    return outputs, stats


def fuse_directories(member_dirs, m, out_dir, iou=0.5):
    """Fuse matching member directories and return JSON-serializable stats."""
    # Keep the frozen tool's validation-before-output-exists error precedence.
    _validate_member_dirs(member_dirs, m, iou)
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise SystemExit(f"output directory already exists: {out_dir}")
    outputs, stats = _fuse_directory_outputs(member_dirs, m, iou)
    out_dir.mkdir()
    for filename, output in outputs.items():
        with (out_dir / filename).open("w") as target:
            json.dump(output, target)
    return stats


def permutation_votes(member_dirs, m, iou=0.5):
    """Return the directory vote for every positional member permutation."""
    votes = []
    for permutation in itertools.permutations(member_dirs):
        output, _stats = _fuse_directory_outputs(permutation, m, iou)
        votes.append((tuple(str(directory) for directory in permutation), output))
    return votes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fuse = commands.add_parser("fuse", help="fuse matching Raster2Seq prediction directories")
    fuse.add_argument("--member", action="append", required=True, metavar="DIR")
    fuse.add_argument("--m", required=True, type=int)
    fuse.add_argument("--out", required=True, metavar="DIR")
    fuse.add_argument("--iou", default=0.5, type=float)
    fuse.add_argument(
        "--check-permutations",
        action="store_true",
        help="print the full directory vote for every member permutation and an invariance verdict",
    )
    args = parser.parse_args(argv)

    stats = fuse_directories(args.member, args.m, args.out, args.iou)
    print(json.dumps(stats, sort_keys=True))
    if args.check_permutations:
        votes = permutation_votes(args.member, args.m, args.iou)
        rendered_votes = set()
        for member_order, vote in votes:
            rendered_vote = json.dumps(vote, sort_keys=True, separators=(",", ":"))
            rendered_votes.add(rendered_vote)
            print(json.dumps({"member_order": member_order, "vote": vote}, sort_keys=True))
        if len(rendered_votes) == 1:
            print("invariant")
        else:
            print(f"{len(rendered_votes)} distinct outputs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
