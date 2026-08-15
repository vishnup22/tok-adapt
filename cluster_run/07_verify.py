"""Assembles the "full-fledged verification" report: per-stage sanity
checks, held-out eval numbers, and reproducibility pointers, all in one
Markdown file.

Reads:
  - <output_root>/summary.json          (from `tok-adapt pipeline`, dedup+expand)
  - <artifacts>/logs/*.log               (tee'd output from every stage in 05_run_all.sh)
  - <artifacts>/environment.txt, pip_freeze.txt, pytest_output.txt (from 00_preflight.sh)

Metric extraction is regex-over-rich-table-text on purpose (best-effort,
not a structured log format tok_adapt exports) -- every extractor is
wrapped so a parse miss shows up as "could not parse, see <log>" in the
report instead of crashing the whole run at the very last step.

Usage:
    python cluster_run/07_verify.py --output-root cluster_run/output --artifacts cluster_run/artifacts
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def extract_number_after_label(text: str, label: str) -> str | None:
    """Finds the first number on a line containing `label` (rich-table-tolerant)."""
    for line in text.splitlines():
        if label in line:
            m = re.search(r"[-+]?\d[\d,]*\.?\d*", line[line.index(label) + len(label) :])
            if m:
                return m.group(0)
    return None


def check(condition: bool, ok_msg: str, fail_msg: str) -> tuple[bool, str]:
    return (condition, ok_msg if condition else fail_msg)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="cluster_run/output")
    parser.add_argument("--artifacts", default="cluster_run/artifacts")
    args = parser.parse_args()

    output_root = Path(args.output_root)
    artifacts = Path(args.artifacts)
    logs = artifacts / "logs"

    lines: list[str] = []

    def section(title: str) -> None:
        lines.append(f"\n## {title}\n")

    def row(passed: bool, msg: str) -> None:
        lines.append(f"- {'✅' if passed else '❌'} {msg}")

    lines.append("# tok-adapt cluster run -- verification report")

    # --- Reproducibility ---------------------------------------------------
    section("Reproducibility")
    env_text = read(artifacts / "environment.txt")
    for key in ("date_utc", "git_sha", "git_branch", "git_dirty", "python"):
        m = re.search(rf"{key}: (.+)", env_text)
        lines.append(f"- **{key}**: {m.group(1) if m else 'unknown'}")
    lines.append(f"- Full package list: `{artifacts / 'pip_freeze.txt'}`")
    lines.append(f"- Configs snapshotted: `{artifacts / 'pipeline.yaml'}`, `{artifacts / 'accelerate_config.yaml'}`")

    # --- Preflight -----------------------------------------------------------
    section("Preflight gate")
    pytest_text = read(artifacts / "pytest_output.txt")
    m = re.search(r"(\d+) passed(?:, (\d+) skipped)?(?:, (\d+) failed)?", pytest_text)
    if m:
        passed, skipped, failed = m.group(1), m.group(2) or "0", m.group(3) or "0"
        row(failed == "0", f"pytest: {passed} passed, {skipped} skipped, {failed} failed")
    else:
        row(False, "pytest: could not parse result, see artifacts/pytest_output.txt")

    # --- Dedup + expand (from tok-adapt pipeline's summary.json) -----------
    section("Dedup + expand")
    summary_path = output_root / "summary.json"
    summary = json.loads(read(summary_path)) if summary_path.exists() else {}
    dedup = summary.get("stages", {}).get("dedup", {})
    expand = summary.get("stages", {}).get("expand", {})

    if dedup:
        kept = dedup.get("kept_lines", 0)
        row(kept > 0, f"dedup kept {kept} lines (dropped {dedup.get('dropped_language', 0)} by language, "
                       f"{dedup.get('dropped_duplicate', 0)} as near-duplicates)")
    else:
        row(False, "dedup stage summary missing from summary.json")

    if expand:
        base_v, new_v = expand.get("base_vocab_size", 0), expand.get("expanded_vocab_size", 0)
        added = new_v - base_v
        row(added > 0, f"expand added {added} tokens (base {base_v} -> {new_v})")
    else:
        row(False, "expand stage summary missing from summary.json")

    # --- Training stages -----------------------------------------------------
    section("Training stages (CPT / SFT / DPO)")
    for stage_name, stage_dir, log_file in [
        ("CPT", output_root / "03_cpt", logs / "03_cpt.log"),
        ("SFT", output_root / "04_sft", logs / "04_sft.log"),
        ("DPO", output_root / "05_dpo", logs / "05_dpo.log"),
    ]:
        has_weights = stage_dir.exists() and any(stage_dir.glob("*.safetensors")) or any(
            stage_dir.glob("adapter_model.safetensors")
        )
        row(has_weights, f"{stage_name}: output checkpoint present at {stage_dir}")

        log_text = read(log_file)
        loss_str = extract_number_after_label(log_text, "Train loss:")
        if loss_str is not None:
            try:
                loss_val = float(loss_str.replace(",", ""))
                row(loss_val == loss_val and loss_val >= 0, f"{stage_name}: final train loss = {loss_val:.4f}")
            except ValueError:
                row(False, f"{stage_name}: train loss unparseable ('{loss_str}'), see {log_file}")
        else:
            row(False, f"{stage_name}: could not find 'Train loss:' in {log_file}")

    # --- Fertility benchmark --------------------------------------------------
    section("Tokenizer fertility (base vs. expanded)")
    fert_text = read(logs / "fertility_benchmark.log")
    reduction = extract_number_after_label(fert_text, "Token reduction")
    if reduction is not None:
        lines.append(f"- Token reduction (adapted vs. base): **{reduction}%**")
    else:
        lines.append(f"- Could not parse fertility numbers, see {logs / 'fertility_benchmark.log'}")

    # --- Perplexity ------------------------------------------------------------
    section("Held-out perplexity (never-trained-on text)")
    ppl_text = read(logs / "06_perplexity.log")
    adapted_ppl = extract_number_after_label(ppl_text, "Perplexity")
    base_ppl = extract_number_after_label(ppl_text, "Base perplexity")
    if adapted_ppl:
        lines.append(f"- Final model perplexity: **{adapted_ppl}**")
    if base_ppl:
        lines.append(f"- Base model perplexity: **{base_ppl}**")
    if not adapted_ppl:
        lines.append(f"- Could not parse perplexity, see {logs / '06_perplexity.log'}")

    # --- MCQ (Belebele), per language ------------------------------------------
    section("MCQ accuracy (Belebele), per language")
    mcq_logs = sorted(logs.glob("06_mcq_*.log"))
    if not mcq_logs:
        lines.append("- No MCQ logs found.")
    for log_file in mcq_logs:
        lang_code = log_file.stem.replace("06_mcq_", "")
        acc = extract_number_after_label(read(log_file), "MCQ accuracy")
        lines.append(f"- `{lang_code}`: {acc + '%' if acc else 'could not parse, see ' + str(log_file)}")

    # --- BLEU/chrF++, per language pair ----------------------------------------
    section("Translation quality (BLEU / chrF++), per direction")
    bleu_logs = sorted(logs.glob("06_bleu_*.log"))
    if not bleu_logs:
        lines.append("- No translation-eval logs found (flores_plus gated access may not be set up -- "
                      "see cluster_run/06_generate_translations.py docstring).")
    for log_file in bleu_logs:
        pair_name = log_file.stem.replace("06_bleu_", "")
        text = read(log_file)
        bleu = extract_number_after_label(text, "BLEU")
        chrf = extract_number_after_label(text, "chrF++")
        lines.append(f"- `{pair_name}`: BLEU={bleu or '?'}, chrF++={chrf or '?'}")

    # --- Export -----------------------------------------------------------------
    section("Export artifacts")
    gguf_path = output_root / "07_export" / "model.gguf"
    onnx_dir = output_root / "07_export" / "onnx"
    row(gguf_path.exists() and gguf_path.stat().st_size > 0, f"GGUF export: {gguf_path}")
    row(onnx_dir.exists() and any(onnx_dir.iterdir()) if onnx_dir.exists() else False, f"ONNX export: {onnx_dir}")

    # --- Write report -------------------------------------------------------------
    report_path = artifacts / "VERIFICATION_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
