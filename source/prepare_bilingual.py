"""Select every English and Spanish FLEURS test clip between 20 ms and 8 s."""
import argparse
import csv
import io
import json
from pathlib import Path
import tarfile

import soundfile as sf


def prepare(data, output):
    selected = output / "selected"
    selected.mkdir(parents=True, exist_ok=True)
    clips = []
    for locale in ["en_us", "es_419"]:
        with (data / (locale + ".tsv")).open(encoding="utf-8") as f:
            records = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            candidates = {r[1]: r[2] for r in records if 320 <= int(r[5]) <= 128000}
        wanted = set(candidates)
        with tarfile.open(data / (locale + "-full.tar.gz"), "r|gz") as archive:
            for entry in archive:
                name = Path(entry.name).name
                if name not in wanted or not entry.isfile():
                    continue
                audio = archive.extractfile(entry).read()
                info = sf.info(io.BytesIO(audio))
                if info.samplerate != 16000 or info.channels != 1 or not 320 <= info.frames <= 128000:
                    raise ValueError(name)
                (selected / (locale + "-" + name)).write_bytes(audio)
                wanted.remove(name)
                if not wanted:
                    break
        if wanted or not candidates:
            raise ValueError(f"Missing test clips for {locale}")
        clips.extend(dict(locale=locale, file=name, reference=candidates[name]) for name in sorted(candidates))
        print(locale, len(candidates), flush=True)
    (output / "selection.json").write_text(json.dumps(clips, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.archives, args.output)
