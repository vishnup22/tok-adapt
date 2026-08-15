"""Generates {hypothesis, reference} JSONL for the BLEU/chrF++ half of the
held-out eval suite, using openlanguagedata/flores_plus.

tok_adapt has no generation harness of its own (evaluate-downstream
--translations / score_translations() scores text, it doesn't produce
it -- see tok_adapt/evaluation/downstream.py), so this script fills that
gap: load the final trained checkpoint, translate FLORES+ sentences
en->xx and xx->en for each of the 9 non-English target languages, and
write output in exactly the shape `tok-adapt evaluate-downstream
--translations` expects.

IMPORTANT -- flores_plus is GATED on Hugging Face (confirmed live on
2026-08-15; so is its deprecated predecessor facebook/flores, which
redirects to this dataset). Before running this script:
  1. Request/accept access at https://huggingface.co/datasets/openlanguagedata/flores_plus
  2. Make sure HF_TOKEN (or `huggingface-cli login`) is set on the cluster
     with an account that has been granted access.

Because it's gated, this script's column-name assumptions below (`text`
as the sentence column, `iso_639_3`/`iso_15924` as the language/script
split key) could NOT be verified against the live schema the way every
other dataset in this cluster run was -- see cluster_run/README.md's
"Where these codes came from". The script fails loudly with the actual
column list if these guesses are wrong, rather than silently
mis-mapping data.

Usage:
    python cluster_run/06_generate_translations.py \
        --model cluster_run/output/05_dpo \
        --output-dir cluster_run/data/translations
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from lang_map import LANGUAGES  # noqa: E402

CANDIDATE_TEXT_COLUMNS = ["text", "sentence", "source"]
CANDIDATE_SPLIT = "devtest"

PROMPT_TEMPLATES = {
    "to_en": "Translate the following text to English:\n{src}\n\nTranslation:",
    "from_en": "Translate the following English text to {lang_name}:\n{src}\n\nTranslation:",
}


def _resolve_text_column(ds) -> str:
    for candidate in CANDIDATE_TEXT_COLUMNS:
        if candidate in ds.column_names:
            return candidate
    raise RuntimeError(
        f"None of {CANDIDATE_TEXT_COLUMNS} found in flores_plus columns {ds.column_names}. "
        "The gated dataset's schema differs from what this script assumed -- open one column "
        "list entry above and update CANDIDATE_TEXT_COLUMNS."
    )


def _load_flores_config(flores_code: str, split: str):
    from datasets import load_dataset

    try:
        return load_dataset("openlanguagedata/flores_plus", flores_code, split=split)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load openlanguagedata/flores_plus config={flores_code!r} split={split!r}. "
            "Most likely cause: HF_TOKEN isn't set, or this account hasn't been granted access "
            "yet (it's gated -- see this script's module docstring). "
            f"Underlying error: {exc}"
        ) from exc


def generate_batch(model, tokenizer, prompts: list[str], device: str, max_new_tokens: int) -> list[str]:
    import torch

    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    hypotheses = []
    for i, ids in enumerate(out):
        generated = ids[inputs["input_ids"].shape[1] :]
        hypotheses.append(tokenizer.decode(generated, skip_special_tokens=True).strip())
    return hypotheses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path or Hub id of the checkpoint to evaluate.")
    parser.add_argument("--output-dir", default="cluster_run/data/translations")
    parser.add_argument("--split", default=CANDIDATE_SPLIT)
    parser.add_argument("--max-examples", type=int, default=100, help="Per language, per direction.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    import torch

    from tok_adapt.utils import ensure_pad_token, load_model_and_tokenizer

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    )

    print(f"Loading {args.model} on {device} ...")
    model, tokenizer = load_model_and_tokenizer(args.model, device=device)
    ensure_pad_token(tokenizer)
    tokenizer.padding_side = "left"  # required for batched causal-LM generation
    model.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    en_lang = next(lang for lang in LANGUAGES if lang.wiki == "en")
    en_ds = _load_flores_config(en_lang.flores, args.split)
    en_text_col = _resolve_text_column(en_ds)
    en_texts = en_ds[en_text_col][: args.max_examples]

    for lang in LANGUAGES:
        if lang.wiki == "en":
            continue

        xx_ds = _load_flores_config(lang.flores, args.split)
        xx_text_col = _resolve_text_column(xx_ds)
        xx_texts = xx_ds[xx_text_col][: args.max_examples]
        n = min(len(en_texts), len(xx_texts), args.max_examples)

        for direction, (sources, references, prompt_key) in {
            "en_to_xx": (en_texts[:n], xx_texts[:n], "from_en"),
            "xx_to_en": (xx_texts[:n], en_texts[:n], "to_en"),
        }.items():
            print(f"[{lang.name}] {direction}: generating {n} hypotheses ...")
            hypotheses = []
            for start in range(0, n, args.batch_size):
                batch_src = sources[start : start + args.batch_size]
                prompts = [
                    PROMPT_TEMPLATES[prompt_key].format(src=s, lang_name=lang.name) for s in batch_src
                ]
                hypotheses.extend(generate_batch(model, tokenizer, prompts, device, args.max_new_tokens))

            out_path = output_dir / f"{lang.wiki}_{direction}.jsonl"
            with out_path.open("w", encoding="utf-8") as f:
                for hyp, ref in zip(hypotheses, references[:n]):
                    f.write(json.dumps({"hypothesis": hyp, "reference": ref}, ensure_ascii=False) + "\n")
            print(f"  wrote {out_path}")

    print("\nDone. Score each file with:")
    print("  tok-adapt evaluate-downstream --model <checkpoint> --translations <file>")


if __name__ == "__main__":
    main()
