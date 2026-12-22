"""Recreate the English and Spanish edit counts. Never saves recording text."""
import argparse
import csv
import json
import hashlib
import struct
import subprocess
from pathlib import Path

import soundfile as sf
from jiwer import process_words
from evaluate import words
from tok import RefTokenizer
from export import CACT


def original(data, clips, executable, weights):
    if hashlib.sha256(weights.read_bytes()).hexdigest() != CACT:
        raise ValueError("Unexpected model checkpoint")
    cmd = ["sandbox-exec", "-p", "(version 1)(allow default)(deny network*)(deny file-write*)",
           str(executable.resolve()), str(weights)]
    texts = {}
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        try:
            for name in clips:
                audio, rate = sf.read(data / "selected" / name, dtype="float32")
                if audio.ndim != 1 or rate != 16000 or not 320 <= len(audio) <= 128000:
                    raise ValueError(name)
                process.stdin.write(name[:2].encode() + struct.pack("<I", len(audio)) + audio.astype("<f4").tobytes())
                process.stdin.flush()
                texts[name] = json.loads(process.stdout.readline())["text"]
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError("Original runtime failed")
    return texts


def score(labels, systems, output):
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["system", "locale", "clips", "words", "substitutions", "deletions",
                         "insertions", "word_error_pct", "deletion_pct"])
        for system, hypotheses in systems.items():
            if hypotheses.keys() != labels.keys():
                raise ValueError(f"Unexpected clip set for {system}")
            for locale in ["en_us", "es_419"]:
                records = [process_words(" ".join(words(ref)), " ".join(words(hypotheses[key])))
                           for key, ref in labels.items() if key.startswith(locale + "-")]
                s, d, i, h = [sum(getattr(row, field) for row in records)
                              for field in ("substitutions", "deletions", "insertions", "hits")]
                n = s + d + h
                writer.writerow([system, locale, len(records), n, s, d, i,
                                 f"{100*(s+d+i)/n:.2f}", f"{100*d/n:.2f}"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("predictions", type=Path, nargs="+")
    parser.add_argument("--original", type=Path, nargs=2, metavar=("COMPARE", "CACT"))
    args = parser.parse_args()
    clips = json.loads((args.data / "selection.json").read_text())
    labels = {r["locale"] + "-" + r["file"]: r["reference"] for r in clips}
    if len(labels) != len(clips):
        raise ValueError("Duplicate recording")
    tokenizer = RefTokenizer(json.loads((args.models / "tokenizer.json").read_text()))
    systems = {}
    if args.original:
        systems["Cactus 4.2.2"] = original(args.data, labels, *args.original)
    for path in args.predictions:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) != len(labels) or len({r["width"] for r in rows}) != 1:
            raise ValueError("Expected one prediction per recording with a fixed beam width")
        for tag, field in [(1, "greedy"), (rows[0]["width"], "beam")]:
            system = f"Swift {tag}"
            output = {r["file"]: tokenizer.decode(r[field]) for r in rows}
            if system in systems and systems[system] != output:
                raise ValueError(f"Inconsistent predictions for {system}")
            systems[system] = output
    score(labels, systems, args.output)
