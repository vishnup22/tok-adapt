---
name: tok-adapt
description: Drive the tok-adapt CLI to adapt a Hugging Face tokenizer/model to a new language or domain -- vocabulary expansion, embedding alignment, pruning, fertility/perplexity/BLEU evaluation, corpus dedup, CPT/SFT/DPO training, and GGUF/ONNX/vLLM export. Use whenever the user wants to expand or prune a tokenizer's vocabulary, initialize embeddings for newly added tokens, measure tokenizer fertility, run cross-lingual or domain adaptation on an LLM, or export an adapted checkpoint to GGUF/ONNX/vLLM.
when_to_use: Use when the user mentions tok-adapt, tokenizer expansion/pruning, vocabulary adaptation, cross-lingual fine-tuning of a Hugging Face model, embedding initialization for new tokens, or wants to run the dedup -> expand -> align-embeddings -> CPT -> SFT -> DPO -> evaluate -> export pipeline in this repo.
---

# tok-adapt

`tok-adapt` is a Python library + CLI (installed as the `tok-adapt` console
command; entry point `tok_adapt.cli:cli`) for adapting Hugging Face
tokenizers and embedding layers to a new language or domain, plus an
end-to-end training/export pipeline built on top of it. This skill teaches
you how to drive it correctly -- flags drift faster than this file does, so
**always confirm exact options with `tok-adapt <command> --help` before
running a command for the first time in a session.**

## Install

Base install gives you the CLI skeleton and the tokenizer/embedding
commands (`expand`, `align-embeddings`, `prune`, `benchmark`). Every other
stage needs its own extra -- installing only what's needed avoids pulling
heavy deps (torch/vllm/onnx) unnecessarily:

| Stage / command                          | Extra needed                          |
|-------------------------------------------|----------------------------------------|
| `expand`, `align-embeddings`, `prune`, `benchmark` | none (base install)            |
| `dedup`                                    | `dedup`                               |
| `train-cpt`, `train-sft`, `train-dpo`      | `train`                               |
| `evaluate-downstream` (BLEU/chrF++)        | `eval`                                |
| `export-gguf`, `export-onnx`               | `export`                              |
| `serve-vllm`                               | `serve` (Linux/WSL only -- no native Windows vLLM build) |
| `pipeline` (full run) or examples/run_pipeline.py | `pipeline` (bundles dedup+train+eval+export) |

```bash
pip install -e ".[dev]"          # base + tests, for local dev on this repo
pip install "tok-adapt[pipeline]"  # everything needed for an end-to-end run
```

On Windows PowerShell, put multi-flag commands on one line or use the
backtick (`` ` ``) for line continuation instead of `\`.

## Pipeline order

```
dedup  ->  expand  ->  align-embeddings  ->  train-cpt  ->  train-sft  ->  train-dpo  ->  evaluate-*  ->  export-*
(Phase 1)  (Phase 2)   (Phase 3)             (Phase 4: CPT/SFT/DPO)                       (Phase 5)      (Phase 6)
```

`prune` and `benchmark` are utilities you can run at any point (prune to
shrink a vocabulary, benchmark to compare tokenizer fertility between a
base and adapted tokenizer). `pipeline` runs the whole chain from one YAML
config -- see below.

## Command reference

Purpose and required flags for each subcommand. Optional flags have
defaults; check `--help` for the current full list before assuming one.

- **`tok-adapt dedup --input <path>... --output <dir> [--languages hi,te] [--corpus-a-max-bytes N]`**
  Phase 1. Deduplicates and language-filters raw corpora, splitting into
  `corpus_a.txt` (small, for tokenizer training) and `corpus_b.txt` (large,
  for CPT). `--input` is repeatable (files or directories).

- **`tok-adapt expand --model <hub-id-or-path> --corpus <file> --add-vocab-size N --output <dir> [--algorithm bpe|unigram]`**
  Phase 2. Trains a sub-tokenizer on the target corpus and merges its
  vocabulary into the base model's tokenizer. `--add-vocab-size` is how
  many new tokens to add (README's worked example uses 800 for a small
  Hindi/Telugu sample corpus -- scale with corpus size and target
  language's script overlap with the base vocab).

- **`tok-adapt align-embeddings --model <hub-id-or-path> --tokenizer <expanded-tokenizer-dir> --output <dir> [--strategy subword_mean]`**
  Phase 3. Resizes the model's embedding matrix and initializes the new
  tokens' embedding rows (currently only `subword_mean`: mean of the new
  token's subword-piece embeddings under the *original* tokenizer).

- **`tok-adapt prune --model <hub-id-or-path> --corpus <file> --output <dir> [--min-frequency N] [--keep-special-tokens/--no-keep-special-tokens]`**
  Drops vocabulary entries that don't appear (or appear rarely) in a
  reference corpus, then shrinks the embedding matrix to match.

- **`tok-adapt benchmark --base-tokenizer <id-or-path> --adapted-tokenizer <id-or-path> --text-file <file>`**
  Prints a fertility/compression comparison table (tokens-per-word,
  compression ratio, % token reduction) between two tokenizers on the same
  text.

- **`tok-adapt train-cpt --model <path> --corpus <corpus_b.txt> --output <dir> [--use-lora/--no-use-lora] [--num-train-epochs F] [--max-steps N] [--per-device-train-batch-size N] [--learning-rate F]`**
  Phase 4a. Continued pretraining on Corpus B (the large deduped corpus),
  typically on a vocabulary-expanded + embedding-aligned model. LoRA is on
  by default.

- **`tok-adapt train-sft --model <path> --data <jsonl> --output <dir> [same LoRA/epoch/batch/lr flags]`**
  Phase 4b. Supervised fine-tuning. `--data` is JSONL of `{text}` or
  `{prompt, response}` records.

- **`tok-adapt train-dpo --model <path> --data <jsonl> --output <dir> [--beta F] [same LoRA/epoch/batch/lr flags]`**
  Phase 4c. Preference alignment. `--data` is JSONL of
  `{prompt, chosen, rejected}` records.

- **`tok-adapt evaluate-perplexity --model <path> --text-file <file> [--base-model <path>]`**
  Phase 5a. Perplexity on held-out text; pass `--base-model` to compare
  against the pre-adaptation checkpoint.

- **`tok-adapt evaluate-downstream --model <path> [--translations <jsonl>] [--mcq <jsonl>]`**
  Phase 5b. BLEU/chrF++ on `{hypothesis, reference}` pairs and/or
  multiple-choice accuracy on `{question, choices, answer_index}` records.
  Needs the `eval` extra for sacrebleu.

- **`tok-adapt export-gguf --model <path> --output <file.gguf> [--outtype f32|f16|bf16|q8_0] [--llama-cpp-dir <path>]`**
  Phase 6a. Exports to GGUF for llama.cpp-family runtimes.

- **`tok-adapt export-onnx --model <path> --output <dir> [--task text-generation-with-past]`**
  Phase 6b. Exports to ONNX via optimum. This repo pins `optimum==2.1.0` /
  `optimum-onnx==0.1.0` exactly and monkeypatches around a lazy-import
  registration bug -- don't suggest bumping these without checking
  `tok_adapt/export/onnx_export.py`'s comments first.

- **`tok-adapt serve-vllm --model <path> [--host 0.0.0.0] [--port 8000]`**
  Serves the model via vLLM. Linux/WSL only.

- **`tok-adapt pipeline --config <pipeline.yaml>`**
  Runs the full dedup -> expand -> CPT -> SFT -> DPO -> eval -> export chain
  from one YAML config. The config schema is defined by the pydantic
  models in `tok_adapt/pipeline.py` (`DedupStageConfig`, `ExpandStageConfig`,
  `CPTStageConfig`, `SFTStageConfig`, `DPOStageConfig`,
  `EvaluateStageConfig`, `ExportStageConfig`, `PipelineConfig`) -- read that
  file to get the exact current field names rather than guessing, since
  this is the one place drift would silently produce a validation error.

## Worked example (base install, no training)

```bash
tok-adapt expand --model gpt2 --corpus ./examples/domain_corpus.txt --add-vocab-size 800 --output ./expanded-model
tok-adapt align-embeddings --model gpt2 --tokenizer ./expanded-model --output ./aligned-model
tok-adapt benchmark --base-tokenizer gpt2 --adapted-tokenizer ./expanded-model --text-file ./examples/domain_corpus.txt
```

`examples/quickstart.py` runs an equivalent flow via the Python API
(`VocabularyExpander`, `EmbeddingInitializer`, `FertilityEvaluator` --
importable directly from `tok_adapt`) if the user wants library usage
instead of the CLI.

## Working with the maintainer

This is `vishnup22/tok-adapt`, a solo-maintained OSS project. When making
changes: don't loosen the `optimum`/`optimum-onnx`/`torchao` pins in
`pyproject.toml` without reading the comment above each one -- they exist
to work around specific, already-diagnosed upstream bugs. Run
`pytest tests/ -v` before proposing any change to `tok_adapt/` as done.
