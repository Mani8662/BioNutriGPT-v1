"""Independent E5 scalar verifier and exact U2 canonical reconstruction.

No MILP or E3 solver functions are imported here. All values are per serving.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import inf, isclose, isfinite
from typing import Any, Mapping, Sequence

from e5_core import CanonicalRow, Food

MACROS=(("DR1TPROT",4.,.10,.35,"protein_pct"),
        ("DR1TCARB",4.,.45,.65,"carb_pct"),
        ("DR1TTFAT",9.,.20,.35,"fat_pct"))


def category_rules(mode: str, allow_zero_dairy: bool = False) -> tuple[dict[str,tuple[int,float]],dict[str,tuple[float,float]]]:
    dairy_min=0 if allow_zero_dairy else 1
    dairy_serv=0. if allow_zero_dairy else 1.
    if mode=="pure_non_vegetarian":
        return ({"non_veg_protein":(1,3),"cereal_grain":(1,3),"vegetable_sabzi":(2,inf),
                 "dal_pulse":(0,2),"dairy":(0,inf)},
                {"non_veg_protein":(2.,4.),"cereal_grain":(3.,5.),"vegetable_sabzi":(2.,4.),
                 "dal_pulse":(0.,3.),"dairy":(0.,2.)})
    if mode=="veg_nonveg_combo":
        return ({"non_veg_protein":(1,2),"dal_pulse":(1,2),"cereal_grain":(1,3),
                 "vegetable_sabzi":(2,inf),"dairy":(dairy_min,inf)},
                {"non_veg_protein":(1.,3.),"dal_pulse":(1.,3.),"cereal_grain":(3.,5.),
                 "vegetable_sabzi":(2.,4.),"dairy":(dairy_serv,2.)})
    if mode=="pure_vegetarian":
        return ({"dal_pulse":(1,2),"cereal_grain":(1,3),"vegetable_sabzi":(2,inf),
                 "dairy":(dairy_min,inf)},
                {"cereal_grain":(3.,5.),"dal_pulse":(2.,3.),"vegetable_sabzi":(2.,4.),
                 "dairy":(dairy_serv,2.)})
    raise ValueError("unknown dietary mode")


@dataclass(frozen=True)
class VerificationResult:
    accepted: bool
    errors: tuple[str,...]
    totals: Mapping[str,float]
    rho_min_u2: float | None
    bottleneck_u2_rule: str | None


@dataclass(frozen=True)
class FullVerifier:
    foods: Mapping[str,Food]
    stage2_input: Mapping[str,Any]
    dietary_mode: str
    excluded_ids: frozenset[str] = frozenset()
    locked_quantities: Mapping[str,int] | None = None
    allow_zero_dairy: bool = False
    max_dishes: int = 8

    def _dossier(self) -> Mapping[str,Any]:
        nested=self.stage2_input.get("stage2_counterfactual_prescription")
        return nested if isinstance(nested,Mapping) else self.stage2_input

    def _specs(self) -> dict[str,Mapping[str,Any]]:
        dossier=self._dossier()
        records=dossier["nutrient_constraint_envelope"]
        specs={str(r["nutrient"]):r for r in records}
        if len(specs)!=len(records) or not {"DR1TKCAL","DR1TPROT","DR1TCARB","DR1TTFAT",
                                               "DR1TSODI","DR1TPOTA","DR1TFIBE"}<=set(specs):
            raise ValueError("incomplete_or_duplicate_nutrient_envelope")
        return specs

    def _target(self) -> float:
        dossier=self._dossier()
        target=float(dossier["energy_prescription"]["target_calories"])
        if not isfinite(target) or target<=0:
            raise ValueError("invalid_energy_target")
        return target

    def canonical_rows(self) -> tuple[CanonicalRow,...]:
        specs=self._specs(); T=self._target(); foods=self.foods
        if not foods or len(foods)!=len(set(foods)):
            raise ValueError("invalid_full_catalog")
        def n(fid: str, code: str) -> float:
            value=foods[fid].nutrients.get(code)
            if value is None or not isfinite(float(value)) or float(value)<0:
                raise ValueError(f"unknown_or_invalid_nutrient:{fid}:{code}")
            return float(value)
        def add(name: str, components: Mapping[str,float], rhs: float, scale: float,
                energy: bool = False) -> CanonicalRow:
            a={fid:sum(coef*n(fid,code) for code,coef in components.items()) for fid in foods}
            d={fid:sum(abs(coef)*n(fid,code) for code,coef in components.items()) for fid in foods}
            return CanonicalRow(name,a,d,rhs,max(scale,1e-6),energy)
        rows=[]
        for code in sorted(specs):
            if code=="DR1TKCAL" or (specs[code].get("rule_provenance") or {}).get("planning_role") in {"report_only","exposure_reporting"}:
                continue
            lo=float(specs[code]["min_bound"]); hi=float(specs[code]["max_bound"])
            tgt=float(specs[code]["target"])
            if isfinite(hi):rows.append(add(f"nutrient_{code}:upper",{code:1.},hi,max(hi,tgt)))
            if isfinite(lo) and lo>0:rows.append(add(f"nutrient_{code}:lower",{code:-1.},-lo,max(lo,tgt)))
        rows.extend((add("energy:upper",{"DR1TKCAL":1.},1.05*T,T,True),
                     add("energy:lower",{"DR1TKCAL":-1.},-.95*T,T,True)))
        for code,factor,lo,hi,label in MACROS:
            rows.append(add(f"{label}:lower",{"DR1TKCAL":lo,code:-factor},0.,T))
            rows.append(add(f"{label}:upper",{code:factor,"DR1TKCAL":-hi},0.,T))
        sod=specs["DR1TSODI"]; pot=specs["DR1TPOTA"]
        b_sod=float(sod["baseline"]);b_pot=float(pot["baseline"])
        ratio=b_sod/(b_pot+1.)
        rows.append(add("sodium_potassium:upper",{"DR1TSODI":1.,"DR1TPOTA":-ratio},
                        ratio,max(b_sod,ratio*b_pot)))
        rows.append(add("fiber_density:lower",{"DR1TKCAL":.014,"DR1TFIBE":-1.},0.,.014*T))
        return tuple(rows)

    def validate_inventory(self, supplied: Sequence[CanonicalRow]) -> None:
        expected=self.canonical_rows()
        if [r.name for r in supplied]!=[r.name for r in expected]:
            raise ValueError("canonical_row_inventory_mismatch")
        for got,want in zip(supplied,expected):
            if (set(got.a)!=set(self.foods) or set(got.d2)!=set(self.foods)
                or got.is_energy!=want.is_energy
                or not isclose(got.rhs,want.rhs,rel_tol=1e-9,abs_tol=1e-8)
                or not isclose(got.scale,want.scale,rel_tol=1e-9,abs_tol=1e-8)
                or any(not isclose(got.a[fid],want.a[fid],rel_tol=1e-9,abs_tol=1e-8)
                       or not isclose(got.d2[fid],want.d2[fid],rel_tol=1e-9,abs_tol=1e-8)
                       for fid in self.foods)):
                raise ValueError(f"canonical_row_coefficient_mismatch:{want.name}")

    def verify(self, basket: Mapping[str,int], attempted_pool: Sequence[str] | None = None) -> VerificationResult:
        errors=[]; specs=self._specs(); T=self._target()
        if attempted_pool is not None and not set(basket)<=set(attempted_pool):
            errors.append("outside_attempted_pool")
        if not set(basket)<=set(self.foods):errors.append("outside_full_catalog")
        if set(basket)&self.excluded_ids:errors.append("excluded_food")
        if any(type(q) is not int or not 1<=q<=3 for q in basket.values()):errors.append("invalid_serving")
        if not 4<=len(basket)<=min(self.max_dishes,8):errors.append("dish_count")
        if any(basket.get(fid,0)!=q for fid,q in (self.locked_quantities or {}).items()):
            errors.append("locked_quantity_mismatch")
        if errors and ("outside_full_catalog" in errors or "invalid_serving" in errors):
            return VerificationResult(False,tuple(errors),{},None,None)
        cats,servs=category_rules(self.dietary_mode,self.allow_zero_dairy)
        counts={cat:sum(self.foods[fid].category==cat for fid in basket) for cat in cats}
        servings={cat:sum(q for fid,q in basket.items() if self.foods[fid].category==cat) for cat in servs}
        for cat,(lo,hi) in cats.items():
            if not lo<=counts[cat]<=hi:errors.append(f"category_variety:{cat}")
        for cat,(lo,hi) in servs.items():
            if not lo<=servings[cat]<=hi:errors.append(f"category_servings:{cat}")
        if self.dietary_mode=="pure_vegetarian" and any(
                self.foods[fid].dietary_type=="non_vegetarian" for fid in basket):
            errors.append("dietary_violation")
        totals={}
        needed=set(specs)|{"DR1TKCAL","DR1TPROT","DR1TCARB","DR1TTFAT","DR1TSODI","DR1TPOTA","DR1TFIBE"}
        for code in needed:
            vals=[self.foods[fid].nutrients.get(code) for fid in basket]
            if any(v is None or not isfinite(float(v)) or float(v)<0 for v in vals):
                if (specs.get(code,{}).get("rule_provenance") or {}).get("planning_role") not in {"report_only","exposure_reporting"}:
                    errors.append(f"unknown_active_nutrient:{code}")
                continue
            totals[code]=sum(float(self.foods[fid].nutrients[code])*q for fid,q in basket.items())
        kcal=totals.get("DR1TKCAL",0.)
        if not .95*T-1e-4<=kcal<=1.05*T+1e-4:errors.append("energy_window")
        kcal_spec=specs["DR1TKCAL"]
        if ((kcal_spec.get("rule_provenance") or {}).get("planning_role")
                not in {"report_only","exposure_reporting"}
                and not float(kcal_spec["min_bound"])-1e-4<=kcal<=float(kcal_spec["max_bound"])+1e-4):
            errors.append("nutrient_bound:DR1TKCAL")
        for code,spec in specs.items():
            if code=="DR1TKCAL" or (spec.get("rule_provenance") or {}).get("planning_role") in {"report_only","exposure_reporting"}:
                continue
            value=totals.get(code)
            if value is None or not float(spec["min_bound"])-1e-4<=value<=float(spec["max_bound"])+1e-4:
                errors.append(f"nutrient_bound:{code}")
        if kcal<=0:errors.append("nonpositive_energy")
        else:
            for code,factor,lo,hi,label in MACROS:
                if code not in totals or not lo-1e-6<=factor*totals[code]/kcal<=hi+1e-6:
                    errors.append(f"amdr:{label}")
            if totals.get("DR1TFIBE",-inf)<.014*kcal-1e-4:errors.append("fiber_density")
        sod=totals.get("DR1TSODI",inf);pot=totals.get("DR1TPOTA",0.)
        ratio=float(specs["DR1TSODI"]["baseline"])/(float(specs["DR1TPOTA"]["baseline"])+1.)
        if sod/(pot+1.)>ratio+1e-4:errors.append("sodium_potassium")
        radius=inf;bottleneck=None
        if not errors:
            for row in self.canonical_rows():
                slack=row.rhs-sum(row.a[fid]*q for fid,q in basket.items())
                if slack < -1e-4:errors.append(f"canonical_nominal:{row.name}")
                sensitivity=sum(row.d2[fid]*q for fid,q in basket.items())
                if sensitivity>1e-12 and slack/sensitivity<radius:
                    radius=slack/sensitivity;bottleneck=row.name
        return VerificationResult(not errors,tuple(errors),totals,
                                  None if radius==inf else max(0.,radius),bottleneck)
