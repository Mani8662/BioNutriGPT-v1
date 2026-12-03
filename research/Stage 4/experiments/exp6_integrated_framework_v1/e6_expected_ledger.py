"""Independent scripted restriction ledger; never reads router output."""
from dataclasses import dataclass, field, replace
from e6_contracts import Restrictions

@dataclass
class ExpectedLedger:
    current: Restrictions = field(default_factory=Restrictions)
    allergies: frozenset[str] = frozenset()
    version: int = 1
    history: dict = field(default_factory=dict)
    pending: Restrictions | None = None

    def __post_init__(self):
        self.history.setdefault(self.version, self.current)

    def apply(self, action, args, *, independently_validated=False):
        if action == "report_allergy":
            self.allergies |= {str(args["allergen"]).strip().lower()}
            self.pending = None
        elif action == "propose":
            base = self.current
            self.pending = replace(base,
                excluded=base.excluded | frozenset(args.get("excluded_food_ids",())),
                excluded_ingredients=base.excluded_ingredients | frozenset(args.get("excluded_ingredient_codes",())),
                locked=tuple(sorted({**dict(base.locked),**dict(args.get("locked_food_quantities",()))}.items())),
                preferred=base.preferred | frozenset(args.get("preferred_food_ids",())),
                meal_requirements=tuple(sorted({**dict(base.meal_requirements),**dict(args.get("meal_requirements",()))}.items())),
                max_dishes=args.get("max_active_dishes") or base.max_dishes)
        elif action == "accept":
            if self.pending is None or not independently_validated:
                raise ValueError("no independently verified pending revision")
            self.version=max(self.history)+1
            self.current=self.pending
            self.history[self.version]=self.current
            self.pending=None
        elif action == "rollback":
            self.version=int(args["version"])
            self.current=self.history[self.version]
            self.pending=None  # patient allergies deliberately persist
        elif action in {"failed_optimization","refusal","unavailable_reference","unavailable_proposal"}:
            self.pending=None
        elif action in {"stale_accept","medical_refusal","infeasible_request"}:
            pass
        else:
            raise ValueError("unknown script action")
