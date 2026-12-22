"""Score Tests/Evaluate.swift JSON lines against the prepared FLEURS selection."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
import soundfile as sf

from evaluate import distance, words
from tok import RefTokenizer


def score(data, predictions, models, out):
    clips = json.loads((data / "selection.json").read_text(encoding="utf-8"))
    references = {f"{c['locale']}-{c['file']}": c for c in clips}
    if not clips or len(references) != len(clips):
        raise ValueError("Empty or duplicate selection")

    # Match by locale and filename. Swift and Python use different clip orders.
    rows = {}
    with predictions.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            # The original width-3 benchmark used sec3 and no explicit width.
            if "width" not in row and "sec3" in row:
                row["width"] = 3
                row["secBeam"] = row.pop("sec3")
            name = Path(row["file"]).name
            if name in rows or name not in references:
                raise ValueError(f"Duplicate or unexpected prediction for {name}")
            rows[name] = row
    if rows.keys() != references.keys():
        raise ValueError(f"Missing {len(references) - len(rows)} predictions")
    widths = {r["width"] for r in rows.values()}
    if widths not in ({2}, {3}, {5}):
        raise ValueError("Expected one beam width (2, 3 or 5) for the entire run")
    width = widths.pop()

    tokenizer = RefTokenizer(json.loads((models / "tokenizer.json").read_text(encoding="utf-8")))
    reports = {"greedy": [], "beam": []}
    times = {"greedy": [], "beam": []}
    duration = 0
    for name, row in sorted(rows.items()):
        clip = references[name]
        reference = words(clip["reference"])
        duration += sf.info(data / "selected" / name).duration
        for method, field in (("greedy", "sec1"), ("beam", "secBeam")):
            ids = row[method]
            if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < 8192 for i in ids):
                raise ValueError(f"Invalid {method} tokens for {name}")
            seconds = row[field]
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError(f"Invalid {method} timing for {name}")
            times[method].append(seconds)
            edits = distance(reference, words(tokenizer.decode(ids)))
            digest = hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()
            reports[method].append((clip["locale"], clip["file"], len(reference), edits, digest))

    out.mkdir(parents=True, exist_ok=True)
    for method, records in reports.items():
        suffix = f"beam{width}" if method == "beam" and width != 3 else method
        with (out / f"native-{suffix}.csv").open("w", newline="", encoding="utf-8") as report:
            writer = csv.writer(report, lineterminator="\n")
            writer.writerow(["locale", "file", "words", "edits", "token_sha256"])
            writer.writerows(records)
        count = sum(r[2] for r in records)
        edits = sum(r[3] for r in records)
        seconds = sum(times[method])
        label = f"beam {width}" if method == "beam" else method
        print(f"{label}: {len(records)} clips, {edits}/{count} edits/words, "
              f"WER {100 * edits / count:.2f}%, median {1000 * median(times[method]):.2f} ms, "
              f"{seconds:.2f} s for {duration:.2f} s of audio, RTF {seconds / duration:.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory prepared with evaluate.py --prepare")
    parser.add_argument("predictions", type=Path, help="JSONL output of the Swift evaluator")
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Destination directory for both CSVs")
    args = parser.parse_args()
    score(args.data, args.predictions, args.models, args.out)
