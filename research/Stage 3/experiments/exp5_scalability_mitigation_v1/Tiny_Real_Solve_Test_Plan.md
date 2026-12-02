# Future bounded E5 real-solver integration checks

Prepared, not executed. Run only after E4 intensive work ends and a separate execution decision. The five cases in tests/test_e5_tiny_real_solve.py are skipped by default. Each real worker gets a 20-second watchdog allowance and one-second result reserve, with synthetic fixtures only.

PowerShell commands from the isolated E5 worktree:

    $env:E5_ALLOW_TINY_REAL_SOLVES='1'
    python -B -m pytest 'research/Stage 3/experiments/exp5_scalability_mitigation_v1/tests/test_e5_tiny_real_solve.py' -q
    Remove-Item Env:E5_ALLOW_TINY_REAL_SOLVES

Acceptance: all cases pass without unexplained overrun or orphan process. Pure matrix capture must continue showing exact E3 Arm A and C objective, integrality, variable bounds and sparse-row parity. Reduced matrix zero extension must preserve canonical rows and base objective. Real HiGHS A/C results must have acceptable status, integral basket, independent full-catalog feasibility, correct auxiliary-variable interpretation and reconstructed objective consistent with reported objective. Require analytic U2 radius; positive and zero locks; known-allergen exclusion; dietary mode. A separately prepared mocked watchdog test checks interruption and retention of an earlier parent incumbent. The fifth bounded case checks real process interruption and termination confirmation without MILP; incumbent retention remains covered by the mocked controller test.

A synthetic infeasibility or timeout is a failed integration check to investigate, not an evaluation result. Log SciPy/HiGHS version and process lifecycle. Do not use this suite for calibration.
