"""Builds the SFT stage's training data: CohereLabs/aya_dataset filtered
down to our 10 target languages, capped per language so no single
language (Aya's distribution is very uneven) dominates the fine-tune.

Verified live against the Hub on 2026-08-15: CohereForAI/aya_dataset was
renamed to CohereLabs/aya_dataset; schema is
{inputs, targets, language, language_code, annotation_type, user_id},
configs are `default` (train/test) and `demographics`.

Output: JSONL of {"prompt": ..., "response": ...} -- the shape
tok_adapt.training.sft.SupervisedFineTuner expects (see
tok_adapt/training/sft.py's dataset-building code for the exact field
names it reads).

Usage:
    python cluster_run/02_prepare_sft_data.py --output cluster_run/data/sft_data.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from lang_map import LANGUAGES  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="cluster_run/data/sft_data.jsonl")
    parser.add_argument(
        "--max-per-language",
        type=int,
        default=2000,
        help="Cap examples per language after filtering, to keep the fine-tune balanced.",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from datasets import load_dataset

    aya_codes = {lang.aya for lang in LANGUAGES}
    aya_to_name = {lang.aya: lang.name for lang in LANGUAGES}

    ds = load_dataset("CohereLabs/aya_dataset", "default", split="train")

    by_lang: dict[str, list[dict]] = defaultdict(list)
    for row in ds:
        code = row["language_code"]
        if code in aya_codes:
            by_lang[code].append({"prompt": row["inputs"], "response": row["targets"]})

    rng = random.Random(args.seed)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    counts = {}
    with output_path.open("w", encoding="utf-8") as f:
        for code, rows in by_lang.items():
            rng.shuffle(rows)
            kept = rows[: args.max_per_language]
            counts[aya_to_name[code]] = {"available": len(rows), "kept": len(kept)}
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    missing = aya_codes - set(by_lang)
    if missing:
        missing_names = [aya_to_name[c] for c in missing]
        print(f"WARNING: no Aya rows found for: {missing_names} (aya codes {sorted(missing)})")

    print(f"Wrote {sum(c['kept'] for c in counts.values())} SFT examples to {output_path}")
    for name, c in sorted(counts.items()):
        print(f"  {name:<20} kept {c['kept']:>5} / available {c['available']:>6}")

    report_path = output_path.with_suffix(".report.json")
    report_path.write_text(json.dumps(counts, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
