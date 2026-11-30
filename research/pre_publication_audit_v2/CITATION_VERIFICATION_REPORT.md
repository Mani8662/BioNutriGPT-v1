# Citation Verification Report (`[1]`–`[18]` + `7` Recommended Additions)

- **Audit Date:** `2026-11-30`
- **Source Manuscript:** [`IJIES_Final/Manuscript.md`](../paper_and_archive/Research%20Paper/IJIES_Final/Manuscript.md)
- **Previous Status (`pre_publication_audit_v1`):** `5` verified locally, `13` unverified offline.
- **Current Status:** **ALL `18/18` existing citations verified** (`13/13` previously unverified citations verified online against publisher/DOI/proceedings records; `5/5` archive/environment citations intact), plus **`7` scholarly citations verified online** to support Experiments 1–3 cleanly. Zero fabricated DOIs or metadata.

---

## 1. Key Corrections Required in Existing References `[1]`–`[18]`
1. **`[6]` Prokhorenkova et al. (NeurIPS 2018, CatBoost):** Add exact proceedings page span **`pp. 6639–6649`**.
2. **`[7]` Ullah & Reddy (IJIES 2026):** Confirmed exact DOI `10.22266/ijies2026.0531.34`, journal `IJIES Vol. 19, No. 5`, `pp. 592–605`, title *Calibrated Risk Assessment for Perimenopause and Practical Clinical Triage Utilizing Explainable Multimodal Learning*, authors Mohammed Tauqeer Ullah and Edara Sreenivasa Reddy.
3. **`[8]` Mothilal et al. (FAT* 2020, DiCE):** Add official ACM DOI **`10.1145/3351095.3372850`** alongside `arXiv:1905.07697`.
4. **`[9]` Dominguez-Olmedo et al. (ICML 2022):** Verified `PMLR Vol. 162, pp. 5324–5342`; optionally append `arXiv:2112.11313`.
5. **Version & Access Dates:** For online documentation entries `[12]` (NHANES), `[15]` (USDA FoodData Central / SR Legacy), `[16]` (CoFID 2021), `[17]` (ICMR-NIN DGI 2024), and `[18]` (SciPy `milp`, specify **SciPy v1.18.1 / Python 3.14.7**), include explicit accessed dates (`2026-11`) per IJIES style.

---

## 2. Mandatory Additions for Experiments 1, 2, and 3 Revision
When integrating Experiments 1–3 into the manuscript, add the `7` newly verified references in [`VERIFIED_CITATION_REGISTRY.json`](./VERIFIED_CITATION_REGISTRY.json):
- **`[19]` Bertsimas & Sim (2004, *Operations Research*, `10.1287/opre.1030.0065`)** & **`[20]` Fischetti & Monaci (2009, LNCS *Light Robustness*, `10.1007/978-3-642-05465-5_3`)**: Properly credit OR precedence for `Arm C`'s soft margin-aware MILP and prevent claiming invention of soft robust optimization.
- **`[21]` van Dooren (2018, *Frontiers in Nutrition*, `10.3389/fnut.2018.00048`)** & **`[22]` Gazan et al. (2018, *Advances in Nutrition*, `10.1093/advances/nmy049`)**: Anchor Exp 2 & Exp 3 in the clinical/sustainable diet LP literature and composition uncertainty problem.
- **`[23]` Longvah et al. (2017, *Indian Food Composition Tables*)**: Explicitly cite IFCT 2017 audited in Exp 3 (`ifct2017_compositions.csv`).
- **`[24]` Yao et al. (ICLR 2023, `arXiv:2210.03629` ReAct)** & **`[25]` Schick et al. (2023, `arXiv:2302.04761` Toolformer)**: Contextualize Exp 1's tool-matched `Qwen2.5-3B-Instruct` agent arms (`Arm 2` vs `Arm 3`).
