"""Builds a synthetic {prompt, chosen, rejected} set for the DPO stage,
derived from the already-prepared SFT data (02_prepare_sft_data.py).

This is explicitly a PIPELINE-VERIFICATION set, not a real preference
dataset: there's no off-the-shelf multilingual preference corpus covering
all 10 target languages (confirmed while scoping this run -- see
cluster_run/README.md). `chosen` is the real Aya response; `rejected` is
a mechanically degraded version of it (truncated + word-shuffled) that is
reliably worse without needing a second model or human judgment. This is
enough to exercise train-dpo's loss/gradient path correctly (chosen must
score higher than rejected), but the resulting DPO checkpoint should NOT
be read as evidence of real preference alignment -- only as evidence the
mechanics ran correctly end to end. Swap this script out for real
preference data before treating the DPO stage's output as production.

Usage:
    python cluster_run/03_prepare_dpo_data.py \
        --sft-jsonl cluster_run/data/sft_data.jsonl \
        --output cluster_run/data/dpo_data.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def degrade(response: str, rng: random.Random) -> str:
    """Mechanically produces a worse response: truncate then shuffle words.

    Truncation alone can be "worse but still coherent"; shuffling the
    truncated remainder additionally breaks fluency, giving DPO a
    response that's unambiguously lower-quality on both
    length/completeness and coherence.
    """
    words = response.split()
    if not words:
        return response
    keep = max(1, len(words) // 2)
    truncated = words[:keep]
    rng.shuffle(truncated)
    return " ".join(truncated)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-jsonl", default="cluster_run/data/sft_data.jsonl")
    parser.add_argument("--output", default="cluster_run/data/dpo_data.jsonl")
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Cap total DPO examples (default: use every SFT row, minus min-response-words filtering).",
    )
    parser.add_argument(
        "--min-response-words",
        type=int,
        default=6,
        help="Skip rows whose response is too short to meaningfully truncate+shuffle.",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    sft_path = Path(args.sft_jsonl)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    kept = 0
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            if args.max_examples is not None and kept >= args.max_examples:
                break
            response = row["response"]
            if len(response.split()) < args.min_response_words:
                continue
            triple = {
                "prompt": row["prompt"],
                "chosen": response,
                "rejected": degrade(response, rng),
            }
            f.write(json.dumps(triple, ensure_ascii=False) + "\n")
            kept += 1

    print(f"Wrote {kept} DPO verification triples to {output_path} (from {len(rows)} SFT rows)")
    print("Reminder: 'rejected' is mechanically degraded, not a real preference judgment -- see docstring.")


if __name__ == "__main__":
    main()
