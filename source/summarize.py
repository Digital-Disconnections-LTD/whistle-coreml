"""Validate the published evaluation and write summary.csv to stdout."""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
LOCALES = ("en_us", "es_419", "de_de", "fr_fr", "it_it", "nl_nl", "pl_pl")
MODELS = ("cq", "full", "mixed", "int8", "int4", "lut6", "lut4", "lut3", "lut2")


def scores(name):
    with (ROOT / "Results" / (name + ".csv")).open(newline="") as f:
        rows = list(csv.DictReader(f))
    keyed = {(r["locale"], r["file"]): r for r in rows}
    if len(keyed) != len(rows) or Counter(k[0] for k in keyed) != dict.fromkeys(LOCALES, 32):
        raise ValueError(f"Unexpected selection in {name}")
    for r in rows:
        if min(int(r["words"]), int(r["edits"])) < 0:
            raise ValueError(f"Negative count in {name}")
        if name in MODELS and (r["limit"] not in ("0", "1")
                               or not re.fullmatch("[a-f0-9]{64}", r["token_sha256"])):
            raise ValueError(f"Invalid decoder result in {name}")
    return keyed


def totals(rows):
    words = sum(int(r["words"]) for r in rows)
    edits = sum(int(r["edits"]) for r in rows)
    return words, edits, f"{100 * edits / words:.4f}"


def performance(name, observations):
    records = [r for r in observations if r["variant"] == name]
    compile_time, = [r["compileSeconds"] for r in records if "compileSeconds" in r]
    runs = sorted((r for r in records if "run" in r), key=lambda r: r["run"])
    if [r["run"] for r in runs] != [1, 2, 3, 4, 5]:
        raise ValueError(f"Missing or duplicate trial in {name}")
    for r in runs:
        if (r["policy"] != "cpu" or r["seconds"] != 66842 / 16000 or r["clip"] != "en.wav"
                or not r["stable"] or r["truncated"] or r["language"] != "en" or r["tokens"] != 20):
            raise ValueError(f"Unexpected workload or prediction in {name}")
    def mid(field):
        return median(r[field] for r in runs)
    return dict(compile_s=f"{compile_time:.4f}", first_load_s=f"{runs[0]['loadSeconds']:.4f}",
                load_ms=f"{mid('loadSeconds') * 1000:.3f}", cold_ms=f"{mid('coldSeconds') * 1000:.3f}",
                warm_ms=f"{mid('warmSeconds') * 1000:.3f}", warm_rtf=f"{mid('warmSeconds') / runs[0]['seconds']:.6f}",
                peak_rss_mib=f"{mid('peakRSSBytes') / 2**20:.3f}")


def summarize(directory):
    full = scores("full")
    with (ROOT / "Benchmark/results/variants.jsonl").open() as f:
        trials = list(map(json.loads, f))
    for name in (*MODELS, "cactus", "padded"):
        data = scores(name)
        if data.keys() != full.keys() or any(data[k]["words"] != full[k]["words"] for k in full):
            raise ValueError(f"Reference mismatch in {name}")
        words, edits, wer = totals(data.values())
        row = dict(variant=name, clips=len(data), words=words, edits=edits, wer_pct=wer)
        for locale in LOCALES:
            row[locale + "_wer_pct"] = totals([r for k, r in data.items() if k[0] == locale])[2]
        if name in MODELS:
            path = directory / name
            files = [p for p in path.rglob("*") if p.is_file() and not p.name.startswith(".")]
            if not files or not all((path / s).exists() for s in (
                    "Encoder.mlpackage", "Decoder.mlpackage", "engrams.cq2", "mel.f32", "tokenizer.json")):
                raise ValueError(f"Incomplete assets in {path}")
            row["bytes"] = sum(p.stat().st_size for p in files)
            row["matches_full"] = sum(data[k]["token_sha256"] == full[k]["token_sha256"] for k in full)
            row["limit_hits"] = sum(int(r["limit"]) for r in data.values())
            row.update(performance(name, trials))
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, help="Directory containing " + ", ".join(MODELS))
    rows = list(summarize(parser.parse_args().models))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
