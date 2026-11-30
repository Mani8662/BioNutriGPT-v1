# Ethics & Data Governance Inventory

- **NHANES 2007–2020:** Public-use CDC NCHS survey data (`[12]`); de-identified `SEQN` identifiers only.
- **LASI Wave 1:** Access-controlled dataset (`[13]`); restricted files kept in `BioNutriGPT_LASI_Restricted_Data/`. **Unresolved:** Confirm institutional ethics exemption / data-use agreement wording for IJIES publication.
- **USDA SR Legacy (2018-04):** U.S. Government Public Domain (`CC0`, `[15]`).
- **UK CoFID 2021:** Crown Copyright / Open Government Licence v3.0 with attribution (`[16]`); used strictly via `IngredientGapResolver` for INDB ingredient gaps.
- **IFCT 2017:** ICMR-NIN (`ifct2017_compositions.csv`); used strictly via `IngredientGapResolver`.
- **INDB (`PMC11277795`):** Pinned commit `fbdb62bec519c6e2468582a799fb47e194b42558` (`[14]`); **no standalone OSI LICENSE file bundled locally**, so Exp 3 derived catalogs are kept in local restricted storage rather than redistributed.
- **AI-Use Disclosure:** Present in `IJIES_Final/Manuscript.md` (L256–258, disclosing OpenAI Codex, Google Gemini, and measured Qwen outputs).
- **Missing Metadata:** Author contributions, funding statement, and conflicts of interest sections are not yet present in `IJIES_Final/Manuscript.md` and require human completion.
