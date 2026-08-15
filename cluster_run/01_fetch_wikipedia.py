"""Phase 0 (cluster run only, not part of tok_adapt itself): pull a
size-capped, per-language Wikipedia corpus for each of the 10 target
languages from wikimedia/wikipedia, and carve off a small held-out slice
per language before any of it reaches dedup/CPT.

Why a separate held-out slice at fetch time: tok_adapt's CorpusPreprocessor
(Phase 1) doesn't do train/held-out splitting -- Corpus B is defined as
"the entire cleaned corpus". If we want evaluate-perplexity to run on text
the model never trained on, that split has to happen before dedup ever
sees the data, not after.

Usage:
    python cluster_run/01_fetch_wikipedia.py --output-dir cluster_run/data/raw

Requires: pip install datasets  (not a tok_adapt dependency; this script's own)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from lang_map import LANGUAGES  # noqa: E402


def _paragraphs(text: str, min_chars: int) -> list[str]:
    """Splits one Wikipedia article's text into paragraph-sized lines.

    tok_adapt's dedup/tokenizer-training code is line-oriented (one
    training example per line), so a raw article's `text` field --
    already newline-joined by wikimedia/wikipedia's cleaning -- is split
    on blank lines rather than kept as one giant multi-paragraph line.
    """
    return [p.strip() for p in text.split("\n") if len(p.strip()) >= min_chars]


def fetch_language(
    wiki_code: str,
    dump_date: str,
    output_dir: Path,
    max_bytes: int,
    heldout_bytes: int,
    min_chars: int,
) -> dict:
    from datasets import load_dataset

    config = f"{dump_date}.{wiki_code}"
    ds = load_dataset("wikimedia/wikipedia", config, split="train", streaming=True)

    train_path = output_dir / "train" / f"{wiki_code}.txt"
    heldout_path = output_dir / "heldout" / f"{wiki_code}.txt"
    train_path.parent.mkdir(parents=True, exist_ok=True)
    heldout_path.parent.mkdir(parents=True, exist_ok=True)

    train_bytes = 0
    held_bytes = 0
    train_lines = 0
    held_lines = 0
    # Fill the held-out slice first (it's small and fixed-size), then
    # switch to filling the much larger train slice. Using the stream's
    # *tail* behavior would require buffering the whole thing, so instead
    # we just take held-out from the front and train from what follows --
    # order within a Wikipedia dump isn't meaningful, so this introduces
    # no bias, but it does mean re-running with a different max_bytes
    # changes which articles land in which split. Fine for a verification
    # run; pin `--dump-date` if exact reproducibility of the split matters.
    with train_path.open("w", encoding="utf-8") as train_f, heldout_path.open("w", encoding="utf-8") as held_f:
        for example in ds:
            paras = _paragraphs(example["text"], min_chars)
            for para in paras:
                line_bytes = len(para.encode("utf-8")) + 1
                if held_bytes < heldout_bytes:
                    held_f.write(para + "\n")
                    held_bytes += line_bytes
                    held_lines += 1
                elif train_bytes < max_bytes:
                    train_f.write(para + "\n")
                    train_bytes += line_bytes
                    train_lines += 1
            if train_bytes >= max_bytes and held_bytes >= heldout_bytes:
                break

    return {
        "wiki_code": wiki_code,
        "config": config,
        "train_lines": train_lines,
        "train_bytes": train_bytes,
        "heldout_lines": held_lines,
        "heldout_bytes": held_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="cluster_run/data/raw")
    parser.add_argument(
        "--dump-date",
        default="20231101",
        help="wikimedia/wikipedia dump-date config prefix. Verified live against the Hub on "
        "2026-08-15 (20231101.en resolves, schema {id,url,title,text}). If this dump date has "
        "since been superseded, the load_dataset call below will fail with a clear "
        "'config not found' error listing valid configs -- pass the current one with this flag.",
    )
    parser.add_argument(
        "--max-bytes-per-language",
        type=int,
        default=300_000_000,
        help="Byte budget for the *train* slice, per language (default 300MB -> ~3GB raw across "
        "10 languages before dedup; dedup/near-dup removal will shrink it further).",
    )
    parser.add_argument(
        "--heldout-bytes-per-language",
        type=int,
        default=2_000_000,
        help="Byte budget for the *held-out* slice, per language (default 2MB), used later for "
        "evaluate-perplexity. Never passed to dedup/CPT.",
    )
    parser.add_argument("--min-chars", type=int, default=40, help="Drop paragraphs shorter than this.")
    parser.add_argument(
        "--languages",
        default=None,
        help="Comma-separated wiki codes to fetch (default: all 10 from lang_map.py).",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    wanted = args.languages.split(",") if args.languages else [lang.wiki for lang in LANGUAGES]

    report = []
    for wiki_code in wanted:
        print(f"[fetch] {wiki_code} (config {args.dump_date}.{wiki_code}) ...", flush=True)
        stats = fetch_language(
            wiki_code,
            args.dump_date,
            output_dir,
            args.max_bytes_per_language,
            args.heldout_bytes_per_language,
            args.min_chars,
        )
        report.append(stats)
        print(
            f"[fetch] {wiki_code}: train={stats['train_lines']} lines/{stats['train_bytes']:,}B, "
            f"heldout={stats['heldout_lines']} lines/{stats['heldout_bytes']:,}B",
            flush=True,
        )

    import json

    report_path = output_dir / "fetch_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDone. Per-language report written to {report_path}")


if __name__ == "__main__":
    main()
