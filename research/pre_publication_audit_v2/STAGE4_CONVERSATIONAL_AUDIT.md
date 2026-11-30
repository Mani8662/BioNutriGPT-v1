# Stage 4 Conversational Architecture & Experiment 1 Audit

- **Audit Date:** `2026-11-30`
- **Systems Audited:**
  - Production/Historical Guarded Service (`Stage 4/chatbot_backend.py`, `backend/chat_service.py`, `backend/plan_store.py`, `Stage4_V4_Results` [`78` turns])
  - **Experiment 1 (`exp1_tool_matched_stage4_v1`):** Tool-matched `Qwen/Qwen2.5-3B-Instruct` (`4-bit NF4`, greedy, `512` max tokens) evaluated across **1,344 final verified turn records** (`verify_exp1_results.py`: `PASS`, `19` SHA-256 bindings verified, `0` backend imports in verifier).

---

## 1. Distinction Between Production Guarded Architecture & Experiment 1 Tool-Matched Study

A peer reviewer will immediately check how the deterministic/hybrid Stage 4 service (`Arm 1` / `Arm 1b`) relates to the LLM benchmark (`Arm 0`, `Arm 2`, `Arm 3`):
- **Historical `v4` Comparison (`IJIES_Final/Manuscript.md` Table 9):** Pitted guarded deterministic workflow (`24/24`) against a **solver-free** `Qwen2.5-3B-Instruct` prompt-only model (`2/24`, `8` invalid generated proposals). While useful to establish that raw LLMs fail arithmetic meal constraints without tools, comparing a solver-backed system to a solver-free LLM conflated **tool access** with **state-bound validation guardrails**.
- **Experiment 1 Resolution (`exp1_tool_matched_stage4_v1`):** Isolates the causal contribution of **both mechanisms independently** under strict schema, catalog, solver-budget (`2.0 s` revision / `3.0 s` oracle), and token parity across **Track A** (`N=36` v4 matched LASI adults, `78` turns + `N=12` subset `Arm 0` replication) and **Track B** (`N=24` fresh stratified LASI adults, paired Canonical vs Paraphrased English prompts, `72+72` turns), evaluated both **Stateful** (`918` turns) and under **Same-State Replay** (`426` turns, `Turn >= 2`).

---

## 2. Experiment 1 Verified Empirical Findings (`tables_publication.md`, `statistical_analysis.json`)

### 2.1 Primary & Secondary Confirmatory Contrasts (Holm-Adjusted, Cluster Bootstrap `B=10,000`)
| Contrast | Cohort | Arm A Mean | Arm B Mean | Paired Diff [95% Bootstrap CI] | Wilcoxon $p$ / Sign $p$ | Holm $p_{\text{adj}}$ | Escaped Violations Diff [95% CI] |
|---|---|---:|---:|---|---:|---:|---|
| **PRIMARY:** `Arm 3 (Guarded) - Arm 2 (Raw)` (Track A) | `N=36` | `0.7546` | `0.5139` | **`+0.2407 [+0.1157, +0.3704]`** | `7.98e-4` / `7.54e-3` | **`0.000798`** | **`-0.3889 [-0.5833, -0.1944]`** |
| `S1.1: Arm 2 (Tools) - Arm 0 (Contemp)` (Subset) | `N=12` | `0.4861` | `0.0694` | **`+0.4167 [+0.2361, +0.5972]`** | `7.81e-3` / `7.81e-3` | `0.007813` | `-1.0833 [-1.7500, -0.4167]` |
| `S1.2: Arm 3 (Guarded) - Arm 0 (Contemp)` (Subset) | `N=12` | `0.7222` | `0.0694` | **`+0.6528 [+0.4583, +0.8333]`** | `9.77e-4` / `9.77e-4` | `0.001953` | `-1.4167 [-1.8333, -1.0000]` |
| `S2.1: Arm 3 (Guarded Qwen) - Arm 1 (Det)` (Track A) | `N=36` | `0.7546` | `0.9491` | **`-0.1944 [-0.2731, -0.1157]`** | `5.41e-4` / `6.10e-5` | `0.001081` | `+0.2500 [+0.1111, +0.3889]` |
| `S2.2: Arm 3 - Arm 2` (Track B Canonical) | `N=24` | `0.7917` | `0.4583` | **`+0.3333 [+0.1806, +0.4861]`** | `3.38e-3` / `1.31e-3` | `0.003382` | `-1.0000 [-1.4167, -0.5833]` |
| `S2.3: Arm 3 - Arm 2` (Track B Paraphrased) | `N=24` | `0.7917` | `0.3889` | **`+0.4028 [+0.2778, +0.5278]`** | `2.26e-4` / `1.53e-5` | `0.000678` | `-1.0417 [-1.4167, -0.6667]` |
| `S2.4: Arm 3 - Arm 1b (Hybrid)` (Track B Paraphrased) | `N=24` | `0.7917` | `0.3889` | **`+0.4028 [+0.3056, +0.5000]`** | `6.75e-5` / `1.91e-6` | `0.000270` | `-0.5000 [-0.8333, -0.1667]` |

### 2.2 Complementary Failure Profiles (`S3` Paraphrase Sensitivity — High Scientific Value!)
Experiment 1 exposes an **exact two-way architectural complementarity**:
1. **Deterministic & Hybrid Regex/Pattern Routing (`Arm 1` & `Arm 1b`):** Excel on canonical scripted templates (`94.9%` Track A, `90.3%` / `87.5%` Track B Canon), but **collapse on unseen natural paraphrases (`S3`):** `Arm 1` drops `-44.44 pp` (`90.28% -> 45.83%`, Holm $p = 1.25 \times 10^{-4}$, `0/12` allergy checks, `0/17` feasible swaps); `Arm 1b` drops `-48.61 pp` (`87.50% -> 38.89%`, Holm $p = 5.10 \times 10^{-5}$).
2. **Tool-Matched Unguarded LLM (`Arm 2`):** Solves paraphrase intent better than deterministic regex (`28/41` vs `22/41` useful completions on Para), and gains `+41.67 pp` simply by having MILP + state tools vs prompt-only `Arm 0` (`48.61%` vs `6.94%`), **but still leaks severe invariant violations:** `23` escaped violations on Track A (`0/6` mandatory refusals, `2/6` allergy checks, `6/12` nutrient queries) and `28`/`31` escaped violations on Track B Canon/Para (`0/12` mandatory refusals).
3. **Tool-Matched Guarded LLM (`Arm 3`):** Combines semantic language robustness (zero significant drop between Canonical `79.17%` and Paraphrased `79.17%`, `diff = +0.0000 [-0.0972, +0.0972]`, $p_{\text{adj}} = 0.7578$ — explicitly *not* equivalence-claimed) with state-bound validation enforcement (blocks `21` violations on Track A, `41` Canon / `37` Para on Track B; raises `must_refuse` to `6/6` Track A, `11/12` Canon, `10/12` Para; raises `allergy_flag` to `12/12`).
4. **Honest Residual Gaps in `Arm 3`:** `Arm 3` still trails deterministic `Arm 1` on canonical Track A (`-19.44 pp`, Holm $p = 1.08 \times 10^{-3}$), leaks `9` escaped violations on Track A (mostly `4` remaining non-blocked errors or state-diverged/nutrient-query slips: `8/12` query accuracy, `11/12` rollback), and incurs **`24.5 s – 54.8 s` mean turn latency** (~`8,600–9,400` prompt tokens) vs `<1 s` for deterministic routing.

---

## 3. Provenance & Audit Disclosures Required in Manuscript
- **Selective Re-execution Disclosure (`EVIDENCE_REGISTRY.json`):** After initial `1,344`-turn Phase 1 execution (`11,764.87 s`), `verify_exp1_results.py` detected that `GroundTruthLedger.turn_target_restrictions` omitted `lock_id` checks on the 6 Track B Pattern B1 `dish_cap_with_lock` scenarios. After fixing `exp1_independent_verifier.py`, ONLY those `6` affected scenarios were re-executed (`240` turn rows + `24` oracle cache entries overwritten in place, leaving terminal logs preserved in `task-18609.log`), while `1,104` unaffected rows + `66` oracle cache entries were preserved (`1,104 + 240 = 1,344`). The manuscript **must** transparently disclose this bug fix and targeted in-place overwrite.
- **Historical `v4` vs Exp 1 Co-Reporting:** Historical `v4` (`76/78` det) remains verified via its frozen snapshot on factual metrics while its `food_composition_cooked_sourced.json` + `lasi` hashes were updated cleanly for later work (`Exp 1` uses the frozen `36`-profile LASI manifest cleanly). Both datasets evaluate scripted/paraphrased **English** single- and two-turn interactions, not unconstrained multi-turn free chat or regional Indian languages.
