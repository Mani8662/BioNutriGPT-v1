# Updated Light Robustness Source Verification — Experiment 4 (`Arm G`)

- **Verification Date:** `2026-12-02`
- **Status:** **`APPROVED_AS_DIETARY_ADAPTATION_WITH_DISCLOSED_LIMITATIONS`** *(Not claimed as an exact reproduction of the paywalled 2009 LNCS chapter)*

---

## 1. Source Accessibility Audit (`2026-12-02`)

| Authoritative Source | Verification Attempt | Observed Result (`2026-12-02`) | Review Scope |
|---|---|---|---|
| **Fischetti & Monaci (2009)**, *Light Robustness*, LNCS 5868, pp. 61–84 (`doi:10.1007/978-3-642-05465-5_3`) | Publisher record & DOI check | Paywalled Springer chapter (full chapter PDF not downloaded). | Metadata/bibliographic record verified only; full chapter **not reviewed**. |
| Author-hosted technical report PDF (`https://www.dei.unipd.it/~fisch/papers/light_robustness.pdf`) | Direct HTTP GET (`timeout=15s`, `urllib`) | `URLError: <urlopen error timed out>` | Unreachable from workspace network. |
| Author-hosted Utrecht 2007 slides (`https://www.dei.unipd.it/~fisch/papers/slides/2007%20Utrecht%20%5Blight_robustness%5D.pdf`) | Direct HTTP GET (`timeout=15s`) + web index check | Direct HTTP timed out; web-indexed summary snippets inspected. | Conceptual structure only (noting early slide squared penalty mentions vs weighted linear form). |
| **Lusby, Larsen & Bull (2018)**, *A Survey on Robustness in Railway Planning*, *European Journal of Operational Research*, Vol. 266, No. 1, pp. 1–15 (`doi:10.1016/j.ejor.2017.07.044`, open DTU Orbit manuscript: `https://backend.orbit.dtu.dk/ws/files/184475733/robustness_survey_6.pdf`) | Direct HTTP GET (`timeout=20s`) + PDF text extraction (`pymupdf`, 33 pages) | **HTTP 200 OK (`259,588` bytes)**; full text extracted directly. | **Section 2 ("Robustness", manuscript pp. 2–6 / PDF pages 3–6, Equations `(1)`–`(4)`) reviewed in full.** |

---

## 2. Authoritative Mathematical Formulation Verified in Lusby et al. (2018)

From **Lusby, Larsen, & Bull (2018)** Section 2 (page 4 of manuscript, PDF page 5), summarizing Fischetti & Monaci (2009) and Schöbel (2014):
- Nominal optimum: $z^* = \min \{c^\top x : Ax \le b,\, x \in X\}$.
- For non-negative slack variables $\gamma_i \ge 0$ ($i = 1, \dots, m$), the **Light Robustness counterpart** minimizes a **weighted linear sum** $\sum_i w_i \gamma_i$ subject to:
  $$\sum_{j=1}^n a_{ij} x_j + \beta(x, \Gamma_i) - \gamma_i \le b_i \quad \forall i = 1,\dots,m \qquad (2)$$
  $$\sum_{j=1}^n c_j x_j \le (1 + \delta) z^* \qquad (3)$$
  $$0 \le \gamma_i \le \beta(x, \Gamma_i) \quad \forall i = 1,\dots,m \qquad (4)$$
- Notice Lusby et al. explicitly state on page 4: *"The chosen values ensure that the optimal solution to the robust counterpart is also feasible for the nominal problem"* and note **Schöbel [2014]** generalizes Light Robustness to arbitrary optimization problems and arbitrary uncertainty sets.

---

## 3. Exact E4 Dietary Adaptation (`arm_g_light_robust_adapted`) & Disclosed Differences

We implement `Arm G` transparently as a **linear dietary adaptation** following **Lusby et al. (2018) Section 2 Equations (2)–(4)** — **NOT** claiming verbatim reproduction of Fischetti & Monaci's original railway timetabling formulation or inaccessible 2009 chapter:

1. **Nominal Feasible Polytope Preserved ($\mathcal{X}_{\text{MILP}}$ before quality cap):** Every nominal constraint $a_r^\top q \le b_r$, integer serving limit $q_i \in \{0,1,2,3\}$, plate/category rule, and dietary restriction remains enforced independently before applying the quality restriction.
2. **Uncertainty Set Adaptation (General Box $U_2$ vs $\Gamma$-Budget):** Following Schöbel's (2014) generalization noted in Lusby et al., the protection term $\beta(x, \Gamma_i)$ is instantiated over the independent food-nutrient cell box $U_2$ at fixed severities $\rho_r \in \{0.045\text{ energy}, 0.050\text{ non-energy}\}$:
   $$\beta_r(q) = \rho_r (d_r^{\text{U2}})^\top q, \qquad d_{r,i}^{\text{U2}} = \sum_k |c_{r,k}| F_{k,i}.$$
3. **Scaled Linear Shortfalls & Explicit Upper Bound (Eq. 2 & Eq. 4):** Using normalized shortfalls $\sigma_r = \gamma_r / S_r$ ($S_r \ge 10^{-6}$ positive patient rule scale):
   $$a_r^\top q + \rho_r (d_r^{\text{U2}})^\top q - S_r \sigma_r \le b_r, \qquad 0 \le S_r \sigma_r \le \rho_r (d_r^{\text{U2}})^\top q \quad \forall r \in \mathcal{R},$$
   and weighted linear objective minimization $\min \sum_{r \in \mathcal{R}} \sigma_r = \sum_{r \in \mathcal{R}} \frac{1}{S_r} \gamma_r$. (Early Utrecht 2007 slides mention squared violation penalties; our implementation uses the weighted linear formulation documented in Lusby et al. Eq. (2)–(4).)
4. **Reference Quality Restriction (`J_A_ref` Adaptation for Time-Limited Non-Negative Objectives, Eq. 3):**
   Because E4 solves MILPs under finite wall-clock budgets where the nominal reference solver (`Arm A`) may stop at a `status=1` time-limited incumbent rather than a proven optimum $z^*$, we label the reference value **$J_A^{\text{ref}}$ (never $z^*$ unless `status == 0` within tolerance, and always log `mip_dual_bound`)** and enforce:
   $$J_A(q) \le J_A^{\text{ref}} + \delta \cdot \max(|J_A^{\text{ref}}|, 1.0).$$
   Using $\max(|J_A^{\text{ref}}|, 1.0)$ provides a mixed **relative-when-$|J_A^{\text{ref}}| \ge 1$, additive-floored-at-$\delta$-when-$|J_A^{\text{ref}}| < 1$** tolerance so near-zero nominal objectives do not collapse to an overly restrictive relative band. Every returned `Arm G` plan is independently checked against this bound.

---

## 4. Limitations Disclosed
- Because the full 2009 Springer LNCS chapter (`pp. 61–84`) and author-hosted `light_robustness.pdf` / `2007 Utrecht` slides could not be retrieved directly, subtle chapter-specific implementation variants (such as alternative slack normalizations or preprocessing heuristics) cannot be verified against the original book chapter.
- `Arm G` is therefore documented strictly as a **linear dietary adaptation grounded directly in Section 2 Equations (2)–(4) of Lusby et al. (2018)**.
