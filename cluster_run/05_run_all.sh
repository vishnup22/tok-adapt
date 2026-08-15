#!/usr/bin/env bash
# Master orchestrator for the 10-language cluster run. Run stages
# 00-04 first (preflight, data fetch/prep); this script covers dedup ->
# expand -> CPT -> SFT -> DPO -> evaluate -> export.
#
# Architecture note -- READ BEFORE CHANGING THIS SCRIPT:
# Only train-cpt/train-sft/train-dpo are wrapped in `accelerate launch`.
# dedup/expand/evaluate/export are plain single-process calls. This is
# not a simplification, it's a correctness requirement: `tok-adapt
# pipeline` runs dedup/expand/evaluate/export in-process alongside
# whatever training stages are enabled. If the *whole* `pipeline` command
# (or these CLI commands) were wrapped in `accelerate launch
# --num_processes 4`, all 4 launched processes would each redundantly
# re-run dedup/expand/evaluate/export -- wasting 3/4 of the CPU work and,
# worse, racing to write the same output files concurrently. Only
# train-cpt/sft/dpo go through HF Trainer/TRL, which is what actually
# knows how to divide work across the 4 ranks. See
# cluster_run/README.md for the full explanation.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUTPUT_ROOT="cluster_run/output"
ACCEL_CONFIG="cluster_run/accelerate_config.yaml"
ARTIFACTS="cluster_run/artifacts"
mkdir -p "$ARTIFACTS/logs"

log_stage() { echo ""; echo "=================================================="; echo "STAGE: $1"; echo "=================================================="; }

require_nonempty_dir() {
  local dir="$1" label="$2"
  if [ ! -d "$dir" ] || [ -z "$(ls -A "$dir" 2>/dev/null)" ]; then
    echo "FATAL: $label expected output at $dir but it's missing/empty." >&2
    exit 1
  fi
}

# --- Stage 1-2: dedup + expand (single process, NOT accelerate launch) ---
log_stage "dedup + expand (tok-adapt pipeline, single process)"
tok-adapt pipeline --config cluster_run/pipeline.yaml 2>&1 | tee "$ARTIFACTS/logs/01_02_dedup_expand.log"
require_nonempty_dir "$OUTPUT_ROOT/01_dedup" "dedup"
require_nonempty_dir "$OUTPUT_ROOT/02_expanded" "expand"

EXPANDED_MODEL="$OUTPUT_ROOT/02_expanded"
CORPUS_B="$OUTPUT_ROOT/01_dedup/corpus_b.txt"

echo "Sanity check: fertility benchmark, base vs. expanded tokenizer"
tok-adapt benchmark \
  --base-tokenizer meta-llama/Llama-3.2-1B \
  --adapted-tokenizer "$EXPANDED_MODEL" \
  --text-file cluster_run/data/raw/heldout/en.txt \
  2>&1 | tee "$ARTIFACTS/logs/fertility_benchmark.log"

# --- Stage 3: CPT (accelerate launch, 4 GPUs) ---
log_stage "CPT (accelerate launch, 4x GPU)"
accelerate launch --config_file "$ACCEL_CONFIG" -m tok_adapt.cli train-cpt \
  --model "$EXPANDED_MODEL" \
  --corpus "$CORPUS_B" \
  --output "$OUTPUT_ROOT/03_cpt" \
  --num-train-epochs 1 \
  --per-device-train-batch-size 2 \
  --learning-rate 2e-4 \
  2>&1 | tee "$ARTIFACTS/logs/03_cpt.log"
require_nonempty_dir "$OUTPUT_ROOT/03_cpt" "CPT"

# --- Stage 4: SFT (accelerate launch, 4 GPUs) ---
log_stage "SFT (accelerate launch, 4x GPU)"
accelerate launch --config_file "$ACCEL_CONFIG" -m tok_adapt.cli train-sft \
  --model "$OUTPUT_ROOT/03_cpt" \
  --data cluster_run/data/sft_data.jsonl \
  --output "$OUTPUT_ROOT/04_sft" \
  --num-train-epochs 3 \
  --per-device-train-batch-size 4 \
  --learning-rate 1e-5 \
  2>&1 | tee "$ARTIFACTS/logs/04_sft.log"
require_nonempty_dir "$OUTPUT_ROOT/04_sft" "SFT"

# --- Stage 5: DPO (accelerate launch, 4 GPUs) ---
log_stage "DPO (accelerate launch, 4x GPU) -- pipeline-verification data, see cluster_run/03_prepare_dpo_data.py"
accelerate launch --config_file "$ACCEL_CONFIG" -m tok_adapt.cli train-dpo \
  --model "$OUTPUT_ROOT/04_sft" \
  --data cluster_run/data/dpo_data.jsonl \
  --output "$OUTPUT_ROOT/05_dpo" \
  --num-train-epochs 1 \
  --per-device-train-batch-size 1 \
  --learning-rate 5e-7 \
  2>&1 | tee "$ARTIFACTS/logs/05_dpo.log"
require_nonempty_dir "$OUTPUT_ROOT/05_dpo" "DPO"

FINAL_MODEL="$OUTPUT_ROOT/05_dpo"

# --- Stage 6: evaluation (single process, --device auto = cuda) ---
log_stage "evaluate-perplexity (base vs. final, held-out text)"
# Concatenate the per-language held-out slices 01_fetch_wikipedia.py
# carved off before dedup ever saw the data -- this text is guaranteed
# to have never been trained on.
cat cluster_run/data/raw/heldout/*.txt > "$ARTIFACTS/heldout_all_languages.txt"
tok-adapt evaluate-perplexity \
  --model "$FINAL_MODEL" \
  --base-model meta-llama/Llama-3.2-1B \
  --text-file "$ARTIFACTS/heldout_all_languages.txt" \
  --device auto \
  2>&1 | tee "$ARTIFACTS/logs/06_perplexity.log"

log_stage "evaluate-downstream --mcq (per language, Belebele)"
for mcq_file in cluster_run/data/mcq/*.jsonl; do
  lang_code="$(basename "$mcq_file" .jsonl)"
  [ "$lang_code" = "report" ] && continue
  tok-adapt evaluate-downstream \
    --model "$FINAL_MODEL" \
    --mcq "$mcq_file" \
    --device auto \
    2>&1 | tee "$ARTIFACTS/logs/06_mcq_${lang_code}.log"
done

log_stage "generate + score translations (FLORES+, BLEU/chrF++)"
echo "NOTE: requires HF access to gated openlanguagedata/flores_plus -- see 06_generate_translations.py docstring."
python cluster_run/06_generate_translations.py \
  --model "$FINAL_MODEL" \
  --output-dir cluster_run/data/translations \
  2>&1 | tee "$ARTIFACTS/logs/06_generate_translations.log"
for trans_file in cluster_run/data/translations/*.jsonl; do
  pair_name="$(basename "$trans_file" .jsonl)"
  tok-adapt evaluate-downstream \
    --model "$FINAL_MODEL" \
    --translations "$trans_file" \
    --device auto \
    2>&1 | tee "$ARTIFACTS/logs/06_bleu_${pair_name}.log"
done

# --- Stage 7: export ---
log_stage "export (GGUF + ONNX)"
tok-adapt export-gguf --model "$FINAL_MODEL" --output "$OUTPUT_ROOT/07_export/model.gguf" \
  --pre-tokenizer-hint llama-bpe --outtype f16 \
  2>&1 | tee "$ARTIFACTS/logs/07_export_gguf.log"
tok-adapt export-onnx --model "$FINAL_MODEL" --output "$OUTPUT_ROOT/07_export/onnx" \
  2>&1 | tee "$ARTIFACTS/logs/07_export_onnx.log"

# --- Stage 8: verification report ---
log_stage "assembling verification report"
python cluster_run/07_verify.py --output-root "$OUTPUT_ROOT" --artifacts "$ARTIFACTS"

echo ""
echo "Full run complete. See $ARTIFACTS/VERIFICATION_REPORT.md"
