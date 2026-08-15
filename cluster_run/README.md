# Cluster run: 10-language cross-lingual adaptation, with verification

Runs tok-adapt's full pipeline (dedup → expand → CPT → SFT → DPO →
evaluate → export) on the world's top 10 languages by total speakers, on
a 4x A100 (40GB) box with no scheduler, plus a verification pass covering
per-stage sanity checks, a held-out eval suite, and reproducibility
artifacts.

**This is a first, small-model verification run** (`meta-llama/Llama-3.2-1B`),
by design — see the base-model discussion below. It proves the pipeline
mechanics end to end on real multilingual data before you commit
multi-day A100 time to a larger checkpoint.

## What's real here vs. what's a stand-in

Be clear-eyed about this before reading the numbers the run produces:

| Data | Status |
|---|---|
| CPT corpus (Wikipedia, 10 languages) | Real |
| SFT data (CohereLabs/aya_dataset) | Real |
| MCQ eval (facebook/belebele) | Real |
| Translation eval (openlanguagedata/flores_plus) | Real, but gated — needs manual access approval |
| **DPO preference data** | **Synthetic, pipeline-verification only** — see `03_prepare_dpo_data.py`. `chosen` is a real Aya response; `rejected` is a mechanically degraded copy of it. This exercises train-dpo's loss/gradient path correctly, but the resulting checkpoint is *not* evidence of real preference alignment. Swap in real preference data before treating Phase 4c's output as production. |

## Where these codes came from

Every dataset here uses a different code scheme for the same language.
`lang_map.py` is the single source of truth; all the codes in it were
verified live against the Hugging Face Hub on 2026-08-15 (not from
possibly-stale training knowledge):

- `wikimedia/wikipedia`: ungated, config `<dump-date>.<2-letter code>`,
  schema `{id, url, title, text}`. Confirmed `20231101.en` resolves.
- `CohereLabs/aya_dataset`: **renamed from `CohereForAI/aya_dataset`** —
  use the new org. Schema `{inputs, targets, language, language_code,
  annotation_type, user_id}`, 3-letter `language_code`.
- `facebook/belebele`: ungated, FLORES-200-style configs (`hin_Deva`,
  etc.), schema `{flores_passage, question, mc_answer1..4,
  correct_answer_num, ...}`.
- `openlanguagedata/flores_plus`: the maintained successor to
  `facebook/flores` (deprecated, redirects here) — **both are gated**.
  Its exact column schema could *not* be verified (gated access blocks
  the schema-preview tool too), so `06_generate_translations.py` resolves
  the text column defensively and fails loud with the real column list if
  its guess is wrong, rather than mis-mapping data silently.
- `meta-llama/Llama-3.2-1B`: gated, base (non-instruct) checkpoint —
  correct starting point for continued pretraining.

## Why not just `accelerate launch tok-adapt pipeline`

Only `train-cpt`/`train-sft`/`train-dpo` are distributed-aware (via HF
Trainer/TRL, which reads the environment `accelerate launch` sets up).
`dedup`/`expand`/`evaluate-*`/`export-*` are plain single-process code —
they don't know anything about `LOCAL_RANK`. If the whole `tok-adapt
pipeline` command (or any of those other commands) were wrapped in
`accelerate launch --num_processes 4`, all 4 launched processes would
each redundantly re-run dedup/expand/eval/export, wasting 3/4 of the CPU
work and racing to write the same output files concurrently — a real
correctness bug, not just an inefficiency. `05_run_all.sh` calls
`train-cpt`/`train-sft`/`train-dpo` through `accelerate launch
--config_file accelerate_config.yaml -m tok_adapt.cli ...` and everything
else as plain single-process `tok-adapt <command> --device auto` calls.

## A library gap this run required patching

`tok_adapt.utils.load_model()` never moved a loaded model onto a GPU —
`expand`/`align-embeddings`/`prune`/`evaluate-perplexity`/
`evaluate-downstream` all silently ran on CPU even with GPUs available,
since none of it goes through the Trainer/Accelerator machinery that the
training path uses for placement. This is now fixed: `load_model()` /
`load_model_and_tokenizer()` take an optional `device` param (default
`None` = unchanged behavior, so the training path — which must not be
pinned to a device before `accelerate launch` assigns ranks — is
untouched), and the five affected CLI commands got a `--device`
flag (default `auto` = cuda if available). See `tok_adapt/utils.py`'s
`load_model` docstring for the full rationale, and `tests/test_utils.py`
for the backward-compatibility tests.

`tok_adapt` also has no translation-generation harness —
`evaluate-downstream --translations` scores pre-generated
`{hypothesis, reference}` pairs, it doesn't produce them.
`06_generate_translations.py` in this directory fills that gap using
`model.generate()` against FLORES+.

## Prerequisites

1. **HF access**, on the account the cluster will authenticate as:
   - Accept the license for `meta-llama/Llama-3.2-1B`
   - Request/accept access to `openlanguagedata/flores_plus` (needed for
     the translation half of the eval suite only — everything else works
     without it)
   - `huggingface-cli login`, or set `HF_TOKEN`
2. **Python deps** this cluster run needs beyond tok_adapt's own extras:
   `pip install "tok-adapt[pipeline]" datasets`
3. 4x A100 (40GB), same machine, no scheduler.

## Run order

```bash
bash cluster_run/00_preflight.sh                       # pytest gate + env fingerprint + repro artifacts

python cluster_run/01_fetch_wikipedia.py                # ~3GB raw text, 10 languages (few minutes-hours, network-bound)
python cluster_run/02_prepare_sft_data.py
python cluster_run/03_prepare_dpo_data.py                # depends on 02's output
python cluster_run/04_prepare_belebele_mcq.py

bash cluster_run/05_run_all.sh                           # dedup -> expand -> CPT -> SFT -> DPO -> eval -> export -> report
```

Everything after `00_preflight.sh` reads `cluster_run/data/`, so re-runs
of `05_run_all.sh` alone are safe/cheap once the data-prep steps have run
once.

Final report: `cluster_run/artifacts/VERIFICATION_REPORT.md`. Per-stage
raw logs: `cluster_run/artifacts/logs/`.

## Known limitations of the verification report

- `tok_adapt.training.*` hardcode `save_strategy="no"`, so no
  `trainer_state.json` / loss curve is persisted per stage — the report
  can confirm the *final* train loss is finite and non-negative, not that
  it monotonically decreased. Good enough to catch "training silently did
  nothing" or "loss is NaN"; not a substitute for watching the actual
  training logs in `artifacts/logs/` if a number looks off.
- Metric extraction in `07_verify.py` is regex-over-rich-table-text
  (tok-adapt's CLI output isn't a structured log format). Each extractor
  fails soft — "could not parse, see `<log>`" in the report — rather than
  crashing the whole run at the last step; check the referenced log
  directly if you see that.
- The DPO stage's data is synthetic — see the table at the top.

## Scaling up from here

Once this small-model run is clean, the same scripts work for a larger
base model — swap `meta-llama/Llama-3.2-1B` in `pipeline.yaml` and
`05_run_all.sh`, and re-check batch sizes against your actual VRAM
headroom (40GB/A100 was the sizing assumption throughout; DPO's
per-device batch size of 1 is already conservative for that).
