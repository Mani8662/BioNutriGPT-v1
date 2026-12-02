# Experiment 4 Development Calibration Results (`calib_20261202T162328Z`)

- **Execution Date:** `2026-12-02`
- **Scope:** Development-only (`N_calib = 25` disjoint NHANES adults × `3` dietary modes = `75` instances/configuration; shared frozen `200`-draw development perturbation archive `calib_perturbations_LOCAL.npz`, seed `202612022`). Zero evaluation records accessed.
- **Total Sequential Wall Time:** `10,418.38 s` (`2.89 hours`) across `33` evaluated configurations (`2,475` verified records; `2,369` accepted baskets independently reconstructed by `e4_independent.py` with **`0` verification failures**).

---

## 1. Prespecified Selection & Deterministic Tie-Breaking Rule
- **Admissibility Filter:** `nominal_valid_count >= Arm_A_valid - 1` (`>= 74 / 75`).
- **Fallback Rule (if zero candidates pass admissibility):** Retain highest `nominal_valid_count` achieved across the grid.
- **Ranking / Tie-Break Tuple:** `(max U2 ±10% participant mean, max U2 ±5% participant mean, max conditional mean rho_min_U2, min lambda_base / delta, min eta, min other_rho, min energy_rho, min ref_budget)`.

---

## 2. Anchor Baselines on Development Cohort (`5.0 s` Budget, Frozen Weights Unchanged)

| Anchor Config | Nominal Valid | Uncond. `U1 ±10%` | Uncond. `U2 ±5%` | Uncond. `U2 ±10%` (Cond.) | Uncond. `U3 ±10%` | Cond. $\rho_{\min}^{\text{U2}}$ | Cond. $L_1$ Err | Mean Obj / $J_A$ | Mean Wall (ms) | Status Counts |
|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|
| `anchor_arm_a_5s` | 75/75 | 0.5042 | 0.6830 | 0.4403 (`0.4403`) | 0.5065 | 0.01503 | 0.9950 | `0.7843` / `0.7843` | 4800.4 | `11` opt, `64` TL |
| `anchor_arm_b_5s` | 75/75 | 0.4425 | 0.6183 | 0.3874 (`0.3874`) | 0.4195 | 0.01183 | 0.4974 | `15.8818` / `1.4562` | 4322.8 | `26` opt, `49` TL |
| **`anchor_arm_c_frozen_5s`** | **75/75** | **0.8801** | **0.9357** | **0.8742** (`0.8742`) | **0.9191** | **0.04518** | **0.9875** | `1.5378` / `0.9384` | 4619.0 | `13` opt, `62` TL |
| `anchor_arm_d_5s` | 66/75 | 0.8094 | 0.8769 | 0.7740 (`0.8795`) | 0.8450 | 0.04380 | 0.9867 | `0.7948` / `0.7948` | 4169.0 | `8` inf, `1` no-plan, `11` opt, `55` TL |
| `anchor_arm_f_5s` | 66/75 | 0.8014 | 0.8800 | 0.7899 (`0.8977`) | 0.8406 | 0.04972 | 0.9837 | `0.8005` / `0.8005` | 4180.1 | `9` inf, `11` opt, `55` TL |
| **`anchor_arm_h_frozen_5s`** | **75/75** | 0.8636 | 0.9329 | **0.8506** (`0.8506`) | 0.9031 | 0.04480 | 0.9987 | `1.1424` / `0.8843` | 4634.5 | `13` opt, `62` TL |

---

## 3. Arm E Fair Severity × Penalty Calibration Grid (`18` Configs, `5.0 s` Budget)

| Candidate ID | Severity ($\rho_E, \rho_{\text{other}}$) | ($\lambda_{\text{base}}, \eta$) | Nominal Valid | `U1 ±10%` | `U2 ±5%` | **`U2 ±10%`** | `U3 ±10%` | Cond. $\rho_{\min}^{\text{U2}}$ | Cond. $L_1$ Err | Mean Wall (ms) | Decision & Reason |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `arm_e_e25p_o25p_lb20_eta0p1` | (2.5%, 2.5%) | (20, 0.10) | 75/75 | 0.7395 | 0.9148 | 0.6823 | 0.7563 | 0.03305 | 1.0195 | 4742.1 | Rejected (lower `U2 ±10%`) |
| `arm_e_e25p_o25p_lb20_eta0p25` | (2.5%, 2.5%) | (20, 0.25) | 75/75 | 0.7456 | 0.9136 | 0.7009 | 0.7636 | 0.03431 | 1.0128 | 4793.8 | Rejected (lower `U2 ±10%`) |
| `arm_e_e25p_o25p_lb50_eta0p1` | (2.5%, 2.5%) | (50, 0.10) | 75/75 | 0.7530 | 0.9161 | 0.6987 | 0.7619 | 0.03431 | 0.9607 | 4745.0 | Rejected (lower `U2 ±10%`) |
| `arm_e_e25p_o25p_lb50_eta0p25` | (2.5%, 2.5%) | (50, 0.25) | 75/75 | 0.7387 | 0.9160 | 0.6749 | 0.7435 | 0.03225 | 0.9554 | 4768.3 | Rejected (lower `U2 ±10%`) |
| `arm_e_e25p_o25p_lb100_eta0p1` | (2.5%, 2.5%) | (100, 0.10) | 75/75 | 0.7593 | 0.9174 | 0.7090 | 0.7755 | 0.03482 | 0.9823 | 4758.9 | Rejected (lower `U2 ±10%`) |
| `arm_e_e25p_o25p_lb100_eta0p25` | (2.5%, 2.5%) | (100, 0.25) | 75/75 | 0.7241 | 0.9146 | 0.6693 | 0.7289 | 0.03312 | 0.9530 | 4845.5 | Rejected (lower `U2 ±10%`) |
| `arm_e_e45p_o50p_lb20_eta0p1` | (4.5%, 5.0%) | (20, 0.10) | 75/75 | 0.8496 | 0.9309 | 0.8281 | 0.8910 | 0.04506 | 0.9769 | 4686.7 | Rejected (lower `U2 ±10%`) |
| `arm_e_e45p_o50p_lb20_eta0p25` | (4.5%, 5.0%) | (20, 0.25) | 75/75 | 0.8454 | 0.9293 | 0.8241 | 0.8862 | 0.04534 | 0.9691 | 4731.3 | Rejected (lower `U2 ±10%`) |
| `arm_e_e45p_o50p_lb50_eta0p1` | (4.5%, 5.0%) | (50, 0.10) | 75/75 | 0.8531 | 0.9328 | 0.8331 | 0.8889 | 0.04554 | 0.9782 | 4679.2 | Rejected (lower `U2 ±10%`) |
| `arm_e_e45p_o50p_lb50_eta0p25` | (4.5%, 5.0%) | (50, 0.25) | 75/75 | 0.8509 | 0.9326 | 0.8323 | 0.8858 | 0.04548 | 1.0060 | 4633.2 | Rejected (lower `U2 ±10%`) |
| `arm_e_e45p_o50p_lb100_eta0p1` | (4.5%, 5.0%) | (100, 0.10) | 75/75 | 0.8523 | 0.9360 | 0.8357 | 0.8885 | 0.04554 | 0.9593 | 4597.5 | Rejected (lower `U2 ±10%`) |
| `arm_e_e45p_o50p_lb100_eta0p25` | (4.5%, 5.0%) | (100, 0.25) | 75/75 | 0.8446 | 0.9359 | 0.8238 | 0.8825 | 0.04554 | 0.9771 | 4546.7 | Rejected (lower `U2 ±10%`) |
| `arm_e_e45p_o80p_lb20_eta0p1` | (4.5%, 8.0%) | (20, 0.10) | 75/75 | 0.8781 | 0.9317 | 0.8662 | 0.9177 | 0.04519 | 0.9807 | 4562.9 | Rejected (lower `U2 ±10%`) |
| `arm_e_e45p_o80p_lb20_eta0p25` | (4.5%, 8.0%) | (20, 0.25) | 75/75 | 0.8722 | 0.9327 | 0.8620 | 0.9158 | 0.04511 | 0.9642 | 4479.3 | Rejected (lower `U2 ±10%`) |
| `arm_e_e45p_o80p_lb50_eta0p1` | (4.5%, 8.0%) | (50, 0.10) | 75/75 | 0.8749 | 0.9333 | 0.8635 | 0.9185 | 0.04500 | 0.9636 | 4372.4 | Rejected (lower `U2 ±10%`) |
| `arm_e_e45p_o80p_lb50_eta0p25` | (4.5%, 8.0%) | (50, 0.25) | 75/75 | 0.8767 | 0.9355 | 0.8707 | 0.9206 | 0.04516 | 0.9798 | 4408.1 | Rejected (lower `U2 ±10%`) |
| **`arm_e_e45p_o80p_lb100_eta0p1`** | **(4.5%, 8.0%)** | **(100, 0.10)** | **75/75** | **0.8814** | **0.9365** | **`0.8725`** | **0.9234** | **0.04516** | **0.9455** | **4349.0** | **SELECTED** (`fallback=False`) |
| `arm_e_e45p_o80p_lb100_eta0p25` | (4.5%, 8.0%) | (100, 0.25) | 75/75 | 0.8771 | 0.9432 | 0.8671 | 0.9245 | 0.04517 | 0.9939 | 4290.9 | Rejected (lower `U2 ±10%`) |

---

## 4. Arm G Two-Budget Quality-Cap Calibration (`9` Configs, Lusby et al. Eq. (2)–(4) Adaptation)

| Budget Mode | Split (`ref / rob`) | $\delta$ | Valid (`/75`) | `U1 ±10%` | `U2 ±5%` | **`U2 ±10%`** (Cond.) | `U3 ±10%` | Cond. $\rho_{\min}^{\text{U2}}$ | Rob / Total Wall (ms) | Ref Status (`/75`) | Decision |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|
| `per_solve_equal_5s` | 5.0 s / 5.0 s | 0.05 | 63 | 0.6306 | 0.7457 | 0.5988 (`0.7129`) | 0.6473 | 0.03522 | 3948.3 / **8748.7** | 11 opt, 64 TL | Rejected (below fallback max `71/75`) |
| `per_solve_equal_5s` | 5.0 s / 5.0 s | 0.10 | 62 | 0.5837 | 0.7028 | 0.5622 (`0.6801`) | 0.6069 | 0.03194 | 4088.0 / **8888.4** | 11 opt, 64 TL | Rejected (below fallback max `71/75`) |
| **`per_solve_equal_5s`** | **5.0 s / 5.0 s** | **0.20** | **71** | 0.8192 | 0.8855 | **0.8027** (`0.8480`) | 0.8477 | 0.04388 | 2740.4 / **7540.8** | 11 opt, 64 TL | **SELECTED (`used_fallback_rule=True`)** |
| `matched_total_5s` | 1.5 s / 3.5 s | 0.05 | 62 | 0.6662 | 0.7459 | 0.6383 (`0.7721`) | 0.6808 | 0.03801 | 2759.1 / **4262.8** | 75 TL | Rejected (below `74/75` threshold) |
| `matched_total_5s` | 1.5 s / 3.5 s | 0.10 | 66 | 0.7171 | 0.7983 | 0.6937 (`0.7883`) | 0.7408 | 0.03919 | 2650.8 / **4154.5** | 75 TL | Rejected (below `74/75` threshold) |
| **`matched_total_5s`** | **1.5 s / 3.5 s** | **0.20** | **74** | **0.8313** | **0.9135** | **`0.8111`** (`0.8221`) | **0.8563** | **0.04291** | 1906.2 / **3409.9** | 75 TL | **SELECTED (`used_fallback_rule=False`)** |
| `matched_total_5s` | 2.0 s / 3.0 s | 0.05 | 53 | 0.5429 | 0.6235 | 0.5197 (`0.7354`) | 0.5615 | 0.03603 | 2598.5 / **4595.7** | 1 opt, 74 TL | Rejected (below `74/75` threshold) |
| `matched_total_5s` | 2.0 s / 3.0 s | 0.10 | 63 | 0.6451 | 0.7345 | 0.6144 (`0.7314`) | 0.6647 | 0.03472 | 2509.8 / **4507.0** | 1 opt, 74 TL | Rejected (below `74/75` threshold) |
| `matched_total_5s` | 2.0 s / 3.0 s | 0.20 | 73 | 0.7987 | 0.8791 | 0.7727 (`0.7939`) | 0.8183 | 0.04066 | 1894.8 / **3892.0** | 1 opt, 74 TL | Rejected (below `74/75` threshold) |

*Key Distinction Reaffirmed:* Above `U1/U2/U3` percentages denote **simulated compliance** under bounded `K=200` draws conditional on the frozen development catalog, NOT worst-case minimax guarantees (since energy's `±5%` nominal envelope limits analytical certified box radius $\rho_{\min}^{\text{U2}} \le 0.050$).
