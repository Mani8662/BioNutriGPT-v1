"""Single-operation entry point for registered E6 backends.
This is an application contract, not a sandbox against malicious Python code.
"""
from e6_budget import MILP_KINDS

class AccountedAdapter:
    def __init__(self, executor, kind, backend):
        if kind not in {"solver","model","tool"}:
            raise ValueError("unknown adapter")
        self.executor, self.kind, self._backend = executor, kind, backend

    def __call__(self, operation, arguments, validate):
        allowed = MILP_KINDS if self.kind == "solver" else {"qwen" if self.kind == "model" else "tool"}
        if operation.kind not in allowed:
            raise ValueError("adapter/accounting kind mismatch")
        def dispatch(**identities):
            value=self._backend(**arguments)
            return {**identities,"value":value}
        return self.executor.execute(operation, dispatch, validate)
