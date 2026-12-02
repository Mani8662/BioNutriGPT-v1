# E4 mathematical verification report — 2026-12-01

The independent oracle derives U1 `d1_i=|sum_k c_k F_ki|` and U2 `d2_i=sum_k |c_k|F_ki` from nutrient cells, not from the solver's canonical-row implementation. Four synthetic rows (Na/K, macro/energy, fiber-like coupled row and single nutrient) were exhaustively checked at all box extreme points; U2 analytical worst case matched enumeration. The tests show strict U2>U1 for a coupled cancellation case and equality for one nutrient. Replacing U2 with U1 is detected as a corrupted result.

For A/B/C/E/H, the added soft variables have no finite upper bounds and do not change the projection onto nominal serving decisions. D/F impose hard robust rows and may eliminate nominal plans. G additionally caps nominal objective; it intentionally changes the feasible projection. Energy remains a single-cell coefficient per food, so its ±5% nominal band limits global certified U2 radius to 5% or below for positive energy. A Monte Carlo ±10% pass rate cannot be called a 10% worst-case certificate.

The smoke independently recalculated nutrient bounds, energy, AMDR, fiber, Na/K and plate categories for each accepted plan. A–D structural dimensions matched the original E2 solver on one development case: A 166/136, B 224/165, C 356/510, D 166/199 variables/constraints. New-arm dimensions were E 230/262, F 166/199, G 229/200, H 353/323 on the same case. These are code-structure checks, not formal proof of all production instances.

Remaining verification before full study: independently reconstruct the complete canonical rule set and objective for every accepted E4 case, inspect solver numerical tolerances, and test G after the original publication is reviewed. The current independent oracle covers principal nutrient/plate rules and synthetic row mathematics; it is not yet a per-case, full-matrix certificate for every possible catalog revision.

Update: the independent oracle now reconstructs the full 63-row canonical set. On the one-case development smoke, all accepted baskets passed those rows and independently reconstructed A/C/E/H objectives matched solver incumbent objectives to numerical tolerance. The 11-test suite also compared independent rows and U2 sensitivities against E2 on a selected food subset. Full-cohort application remains pending.

