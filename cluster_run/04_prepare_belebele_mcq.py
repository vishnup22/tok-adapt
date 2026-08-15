"""Builds the MCQ half of the held-out eval suite from facebook/belebele.

Verified live against the Hub on 2026-08-15: facebook/belebele is
ungated, config names are FLORES-200-style (e.g. `hin_Deva`), schema per
config/test split is
{link, question_number, flores_passage, question, mc_answer1..4,
 correct_answer_num, dialect, ds}.

Transforms each row into the shape tok_adapt.evaluation.downstream.
evaluate_multiple_choice expects: {"question": str, "choices": [str x4],
"answer_index": int}. The passage is prepended to the question (both are
needed to answer a reading-comprehension item; evaluate_multiple_choice
conditions every choice's log-likelihood on the full "question" string).

Writes one JSONL per language (cluster_run/data/mcq/<wiki_code>.jsonl) so
the runner can call `tok-adapt evaluate-downstream --mcq` once per
language and get a per-language accuracy breakdown -- the CLI only
reports one aggregate accuracy per invocation, so a single combined file
would hide exactly the kind of per-language regression a "full-fledged
verification" run is meant to catch.

Usage:
    python cluster_run/04_prepare_belebele_mcq.py --output-dir cluster_run/data/mcq
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from lang_map import LANGUAGES  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="cluster_run/data/mcq")
    parser.add_argument(
        "--max-per-language",
        type=int,
        default=150,
        help="Cap questions per language (each config has 900 rows total; "
        "evaluate_multiple_choice does one forward pass per choice, so this caps eval runtime).",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from datasets import load_dataset

    rng = random.Random(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    counts = {}
    for lang in LANGUAGES:
        ds = load_dataset("facebook/belebele", lang.flores, split="test")
        rows = list(ds)
        rng.shuffle(rows)
        kept = rows[: args.max_per_language]
        counts[lang.wiki] = len(kept)

        lang_path = output_dir / f"{lang.wiki}.jsonl"
        with lang_path.open("w", encoding="utf-8") as f:
            for row in kept:
                item = {
                    "question": f"{row['flores_passage']}\n\n{row['question']}",
                    "choices": [row["mc_answer1"], row["mc_answer2"], row["mc_answer3"], row["mc_answer4"]],
                    "answer_index": int(row["correct_answer_num"]) - 1,
                }
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(counts, indent=2), encoding="utf-8")

    print(f"Wrote {sum(counts.values())} MCQ items across {len(counts)} languages to {output_dir}/<wiki_code>.jsonl")
    for wiki_code, n in counts.items():
        print(f"  {wiki_code:<6} {n}")


if __name__ == "__main__":
    main()
