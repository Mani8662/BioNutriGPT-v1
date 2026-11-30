# High-Reasoning Handover — Phase 2 Manuscript & Novelty Review

1. **Manuscript Integration of Experiments 1, 2, and 3 (`IJIES_Final/Manuscript.md`, L3, L57, L187–200, L226–236):**
   - **Issue:** `IJIES_Final/Manuscript.md` predates Experiments 1, 2, and 3. Section 4.4 / Table 9 still compares the guarded assistant against *solver-free* Qwen (`2/24`) without Exp 1's tool-matched Qwen evaluation (`1,344` turns); Section 4.3 / Table 7 lacks Exp 2's soft margin-aware Arm C (`90.07%` `U2 ±10%` survival vs `45.32%` Arm A, `rho_min_U2 = 4.70%` vs `1.69%`) and Exp 3's scalability breakdown (`670`/`664` catalog, `Arm C` collapsing to `38.00%` nominal valid and `24.37%` `U2 ±10%` survival at `5.0 s`, `640` timeout/gap regressions).
   - **Question:** How should the abstract, contributions, and Sections 3.4–4.5 be restructured to frame Exp 2's robustness gain alongside Exp 3's computational scalability boundary?
2. **Statistical Framing of Negative & Non-Significant Findings (`Exp 3` Block 1, Block 3, Block 4):**
   - **Issue:** Exp 3's primary confirmatory contrast is strongly negative (`-65.25 pp`, `p = 9.9990e-05`), and Block 3/Block 4 CIs span zero (`S2_1`: `[-0.0833, 0.0000]`, `C_indian`: `[-0.0172, +0.0056]`).
   - **Question:** Ensure no equivalence claims are made from zero-spanning CIs and that `10.0 s` budget recovery (`96.67%` nominal valid, `72.30%` survival) is framed strictly as exploratory.
3. **Offline Citations & Ethics/Author Metadata (`IJIES_Final/Manuscript.md`, L252–296):**
   - **Issue:** `13/18` citations could not be verified offline; Author Contributions, Funding, and Conflicts of Interest sections are absent.
   - **Question:** Resolve bibliographic DOIs online and add required IJIES declarations before submission.
4. **Repository Privacy & `*_LOCAL.*` Files (`REPOSITORY_HYGIENE_AUDIT.md`):**
   - **Issue:** `5,324` `LOCAL`-named files exist inside `Less Data/` (though Exp 3's derived tables/journals are isolated externally).
   - **Question:** Confirm `.gitignore` / release-pack exclusions before any public repository release.
