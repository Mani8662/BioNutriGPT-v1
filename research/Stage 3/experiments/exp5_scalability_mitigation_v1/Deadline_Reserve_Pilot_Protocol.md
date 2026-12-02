# Development-only deadline reserve measurement

Goal: set defensible worker-result and parent-finalization reserves before calibration/evaluation. Use only synthetic or development requests, after E4 intensive work ends and bounded real solves are separately authorized.

On target hardware with fixed OS, Python, SciPy/HiGHS and process start method, repeat a small prespecified set across all four arms and three catalog sizes. Use one monotonic clock origin per request. Record separately: parent preprocessing/eligibility, ranking, process startup, matrix construction, solver execution, result extraction/objective read, IPC, worker termination, independent verification and final serialization. Include successful, timed-out, structural-failure and exception responses. Preserve raw traces with stage allowance, solver limit, cutoff, solver calls, actual return time, serialized time, deadline overrun and termination confirmation.

Before viewing pilot data, select worker reserve as the observed maximum extraction-plus-IPC duration, or p99 if the sample supports it, whichever is larger, plus a declared positive scheduling margin. Select finalization reserve analogously from termination, independent verification and final serialization, including failure responses. Recompute HiGHS remaining time immediately before calling it. Preprocessing and ranking remain charged to the common budget.

If the reserves leave insufficient solve time, report the five-second configuration as incompatible and revise budget or design before calibration. Log all overruns. This is best-effort deadline engineering, not a hard real-time guarantee. Freeze reserves, hardware and pilot traces before choosing calibration parameters; never change them using evaluation results.
