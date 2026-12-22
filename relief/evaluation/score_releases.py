"""Score blinded release annotations on 16-frame, 20-fps windows.

EVENTS.csv has one row per subject,clip,rater,method, including the reference.
onsets lists rising-order zero-based release-onset frame indices separated by
spaces. An empty field with status=ok records a readable window with zero releases.
Use boundary for a window whose edge prevents reliable coding of complete events.
Use unreadable for visually uncodeable windows. Either status has empty onsets.
A boundary or unreadable reference excludes that rater-window for all methods.
For an evaluable reference, either output failure leaves its releases unmatched.
Spurious releases are observable only in evaluable reference/readable output pairs.
The status convention excludes an entire boundary-marked window, not individual
events. Use separate manifests for random-window and enriched-window analyses.
"""
import argparse
import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

FRAME_MS = 50
WINDOW_FRAMES = 16
MISS_MS = (WINDOW_FRAMES - 1) * FRAME_MS
COUNT_FIELDS = (
    "rater_windows", "reference_boundary", "reference_unreadable", "evaluable_windows",
    "output_unreadable", "output_boundary", "readable_output_windows",
    "reference_releases", "matched", "missed", "spurious", "matched_error_ms",
)


def match_events(reference, output, tolerance):
    """Maximize ordered matches then minimize their total absolute frame offset."""
    @lru_cache(maxsize=None)
    def best(i, j):
        if i == len(reference) or j == len(output):
            return (0, 0)
        choices = [best(i + 1, j), best(i, j + 1)]
        distance = abs(reference[i] - output[j])
        if distance <= tolerance:
            count, error = best(i + 1, j + 1)
            choices.append((count + 1, error + distance))
        return max(choices, key=lambda pair: (pair[0], -pair[1]))

    return best(0, 0)


def read_annotations(path, reference):
    groups, seen_methods, raters_by_clip = defaultdict(dict), set(), defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fields = ("subject", "clip", "rater", "method", "status", "onsets")
        if not set(fields) <= set(reader.fieldnames or []):
            raise ValueError(f"required columns: {fields}")
        for line, row in enumerate(reader, 2):
            if None in row or any(row[k] is None for k in fields):
                raise ValueError(f"malformed CSV row {line}")
            subject, clip, rater, method, status, onsets = (row[k].strip() for k in fields)
            key = (subject, clip, rater)
            if not all((*key, method)) or method in groups[key]:
                raise ValueError(f"missing identifier or duplicate observation at line {line}")
            if status not in ("ok", "unreadable", "boundary"):
                raise ValueError(f"unknown status at line {line}: {status}")
            indices = tuple(int(value) for value in onsets.split())
            if (status != "ok" and indices or indices != tuple(sorted(set(indices)))
                    or any(index < 0 or index >= WINDOW_FRAMES for index in indices)):
                raise ValueError(f"invalid onset list at line {line}")
            groups[key][method] = (status, indices)
            seen_methods.add(method)
            raters_by_clip[subject, clip].add(rater)
    if reference not in seen_methods or len(seen_methods) < 2:
        raise ValueError("reference and at least one restoration method required")
    for key, annotations in groups.items():
        if annotations.keys() != seen_methods:
            raise ValueError(f"unpaired methods for {key}")
    if len({frozenset(raters) for raters in raters_by_clip.values()}) != 1:
        raise ValueError("all clips must include the same raters; code unscoreable observations explicitly")
    return groups, sorted(seen_methods - {reference})


def counts(reference, output, tolerance):
    row = dict.fromkeys(COUNT_FIELDS, 0)
    row["rater_windows"] = 1
    ref_status, events = reference
    if ref_status != "ok":
        row["reference_" + ref_status] = 1
        return row
    row["evaluable_windows"] = 1
    row["reference_releases"] = len(events)
    status, predictions = output
    if status == "ok":
        row["readable_output_windows"] = 1
        matched, distance = match_events(events, predictions, tolerance)
        row.update(matched=matched, spurious=len(predictions) - matched,
                   matched_error_ms=distance * FRAME_MS)
    else:
        row["output_" + status] = 1
    row["missed"] = len(events) - row["matched"]
    return row


def rates(row):
    def ratio(value, denom):
        return value / row[denom] if row[denom] else None

    return {
        "penalized_ms_per_reference_release":
            ratio(row["matched_error_ms"] + MISS_MS * row["missed"], "reference_releases"),
        "matched_onset_mae_ms": ratio(row["matched_error_ms"], "matched"),
        "miss_fraction": ratio(row["missed"], "reference_releases"),
        "spurious_per_readable_window": ratio(row["spurious"], "readable_output_windows"),
        "unreadable_fraction": ratio(row["output_unreadable"], "evaluable_windows"),
        "output_boundary_fraction": ratio(row["output_boundary"], "evaluable_windows"),
    }


def aggregate(rows, group_fields):
    sums = {}
    for row in rows:
        key = tuple(row[field] for field in group_fields)
        if key not in sums:
            sums[key] = dict.fromkeys(COUNT_FIELDS, 0)
        for field in COUNT_FIELDS:
            sums[key][field] += row[field]
    return [dict(zip(group_fields, key), **total, **rates(total)) for key, total in sorted(sums.items())]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score(manifest, destination, reference, tolerance):
    if tolerance < 0 or tolerance >= WINDOW_FRAMES:
        raise ValueError("tolerance must be between 0 and 15 frames")
    if destination.exists():
        raise ValueError(f"output directory already exists: {destination}")
    groups, methods = read_annotations(manifest, reference)
    windows = []
    for (subject, clip, rater), annotations in sorted(groups.items()):
        for method in methods:
            raw = counts(annotations[reference], annotations[method], tolerance)
            windows.append(dict(subject=subject, clip=clip, rater=rater, method=method,
                                reference_status=annotations[reference][0],
                                output_status=annotations[method][0], **raw, **rates(raw)))
    subjects = aggregate(windows, ("subject", "method"))
    summary = []
    for method in methods:
        group = [s for s in subjects if s["method"] == method]
        # Each subject's denominator pools matched rater-windows. Average defined
        # subject rates equally. Counts in this table still describe all subjects.
        totals = {key: sum(s[key] for s in group) for key in COUNT_FIELDS}
        result = dict(method=method, tolerance_frames=tolerance, miss_penalty_ms=MISS_MS,
                      subjects=len(group), **totals)
        for metric in rates(totals):
            values = [s[metric] for s in group if s[metric] is not None]
            result[metric] = sum(values) / len(values) if values else None
            result[metric + "_subjects"] = len(values)
        summary.append(result)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as work:
        ready = Path(work) / "report"
        ready.mkdir()
        write_csv(ready / "rater_windows.csv", windows)
        write_csv(ready / "subjects.csv", subjects)
        write_csv(ready / "subjects_by_rater.csv", aggregate(windows, ("subject", "rater", "method")))
        write_csv(ready / "summary.csv", summary)
        ready.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("destination", type=Path, help="new output directory")
    parser.add_argument("--reference", default="HR")
    parser.add_argument("--tolerance-frames", type=int, required=True,
                        help="prespecified development-set tolerance, in frames")
    args = parser.parse_args()
    score(args.events, args.destination, args.reference, args.tolerance_frames)
