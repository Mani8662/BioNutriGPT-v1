# Reproducibility Audit

## 1. Frozen Environment & Solver Versions
- **OS:** `Windows-11-10.0.26300-SP0`
- **Python:** `3.14.7`
- **Core Packages:** `numpy 2.5.2`, `pandas 3.0.6`, `scipy 1.18.1` (`scipy.optimize.milp` / HiGHS), `torch 2.14.0+cu130`, `scikit-learn 1.9.1`, `catboost 1.2.10`, `transformers 4.57.3`, `bitsandbytes 0.50.2`, `accelerate 1.12.0`, `matplotlib 3.11.2`, `openpyxl 3.1.5`.
- **LLM (Exp 1 / Stage 4):** `Qwen/Qwen2.5-3B-Instruct`, 4-bit NF4 quantization, `float16` compute, `bnb_4bit_use_double_quant=True`, greedy decoding, `max_new_tokens=512`, `repetition_penalty=1.03` on RTX 3050 Laptop GPU.
- **MILP Solver (Exp 2 / Exp 3):** `scipy.optimize.milp` (HiGHS), `mip_rel_gap=0.01`, `presolve=True`, sequential single-worker execution.

## 2. Public vs. Restricted Reproducibility
- **Publicly Reproducible (with NHANES / USDA / CoFID / INDB public sources):** Stage 1–3 training/evaluation, Experiment 2, and Experiment 3 (except `exp3_catalog_scalability_v1_LOCAL/` must be regenerated via `exp3_catalog_builder.py` + `exp3_cohort_and_perturbations.py`).
- **Restricted Local Datasets Required:** LASI Wave 1 (`BioNutriGPT_LASI_Restricted_Data/`) is required for Stage 4 conversational benchmarks and Experiment 1 (`1,344` turns).
- **Historical Verifier Portability Issue:** `12` historical Stage 1–4 verifiers failed when invoked from repo root without `PYTHONPATH` or CLI flags (`VERIFICATION_EXECUTION_LOG.txt`), whereas `verify_exp1_results.py`, `verify_exp2_results.py`, and `verify_exp3_results.py` passed `6/6` standalone.
