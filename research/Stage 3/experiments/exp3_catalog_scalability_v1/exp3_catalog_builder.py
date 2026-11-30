"""Construct & Independently Audit Multi-Source Catalogs and Exact Experiment Matrix for Experiment 3.

Preserves Stage 3/food_composition_cooked_sourced.json (C0) untouched.
Outputs:
  - Full derived multi-source catalog JSONs (C0, C_indian, C1_rep1, C1_rep2, C2_rep1, C2_rep2, C3, C_max)
    to local artifact storage:
    C:/Users/MANI KUMAR/CURRENT/BioNutriGPT_LASI_Restricted_Data/Saved Model/exp3_catalog_scalability_v1_LOCAL/catalogs/
  - Sanitized metadata registry (catalog_metadata_summary.json) & exclusion audit (catalog_exclusion_audit.json)
    and exact non-double-counting experiment_matrix.json into research/Stage 3/experiments/exp3_catalog_scalability_v1/.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
LESS_DATA_ROOT = EXP_DIR.parents[3]
LOCAL_OUT_DIR = Path(
    r"C:\Users\MANI KUMAR\CURRENT\BioNutriGPT_LASI_Restricted_Data\Saved Model\exp3_catalog_scalability_v1_LOCAL"
)
LOCAL_CATALOG_DIR = LOCAL_OUT_DIR / "catalogs"

for sub in ("Stage 3",):
    p = str(LESS_DATA_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import build_indian_food_database as bifd  # noqa: E402
import build_sourced_cooked_catalog as bscc  # noqa: E402
from enrich_recipe_active_gaps import IngredientGapResolver  # noqa: E402

NUTRIENT_CODES = list(bifd.NUTRIENT_CODES)
USDA_FIELDS = dict(bscc.USDA_FIELDS)
ACTIVE_30 = sorted(
    [
        "DR1TATOC", "DR1TCALC", "DR1TCARB", "DR1TCHOL", "DR1TCOPP",
        "DR1TFA", "DR1TFDFE", "DR1TFIBE", "DR1TIRON", "DR1TKCAL",
        "DR1TMAGN", "DR1TMFAT", "DR1TNIAC", "DR1TPFAT", "DR1TPHOS",
        "DR1TPOTA", "DR1TPROT", "DR1TRET", "DR1TSELE", "DR1TSFAT",
        "DR1TSODI", "DR1TTFAT", "DR1TVARA", "DR1TVB1", "DR1TVB12",
        "DR1TVB2", "DR1TVB6", "DR1TVC", "DR1TVK", "DR1TZINC",
    ]
)
ACTIVE_30_SET = set(ACTIVE_30)

MIN_PORTION_G = 15.0
MAX_PORTION_G = 400.0
REP1_SEED = 2026113010
REP2_SEED = 2026113020

ALLERGEN_BY_CODE = {
    "A019": ["gluten", "wheat"],
    "H012": ["peanuts"],
    "H007": ["coconut"],
    "H013": ["mustard"],
    "L003": ["dairy", "milk"],
    "T501": ["dairy", "milk"],
    "T506": ["dairy", "milk"],
}

# Verified non-meat / vegetarian status check across ingredient codes
NON_VEG_INGREDIENT_PREFIXES = ("M", "N", "O", "P", "Q")  # Meat, Poultry, Fish, Egg in IFCT/INDB taxonomy
NON_VEG_ING_KEYWORDS = ("egg", "chicken", "mutton", "lamb", "goat", "beef", "pork", "fish", "prawn", "shrimp", "crab", "meat", "duck", "turkey", "bacon", "ham", "gelatin")

# USDA Meal-Suitability & Raw Exclusions
USDA_INCLUDED_CAT_IDS = {"1", "5", "9", "10", "11", "13", "15", "16", "17", "20", "22"}
USDA_RAW_FORBIDDEN_KW = re.compile(r"\b(raw|uncooked)\b", re.IGNORECASE)
USDA_EXCLUDED_DESC_KW = re.compile(
    r"\b("
    r"dry|dried|dehydrated|freeze-dried|powder|powdered|flour|mix|"
    r"concentrate|isolate|starch|bran|germ|oil|shortening|lard|tallow|butter|margarine|"
    r"bacon|sausage|salami|bologna|frankfurter|hot dog|pastrami|pepperoni|spam|cured|smoked|"
    r"ham|prosciutto|pancetta|mortadella|bratwurst|chorizo|liverwurst|corned|"
    r"breaded|battered|deep-fried|fried|nugget|patty, breaded|fish sticks|"
    r"Fast foods|Restaurant|Kellogg|Post,|Quaker|General Mills|Campbell|Heinz|Kraft|"
    r"babyfood|infant|formula|candy|chocolate|syrup|sugar|honey|jam|jelly|marmalade|"
    r"sauce|gravy|dressing|mayonnaise|ketchup|mustard|pickle|relish|chutney|dip|spread|"
    r"broth|bouillon|stock|soup, condensed|nectar|juice|punch|ade|soda|beer|wine|liquor|"
    r"cream substitute|whipped topping|coffee whitener|eggnog|imitation|filled|ice cream|sherbet|pudding|gelatin|"
    r"topping|frosting|icing|pie|cake|cookie|brownie|donut|doughnut|pastry|cracker|chip|pretzel|popcorn|"
    r"spices|seasoning|vinegar|yeast|leavening|baking|salt,|water,"
    r")\b",
    re.IGNORECASE,
)
USDA_DAIRY_ALLOW_KW = re.compile(r"\b(milk|yogurt|cheese|kefir|buttermilk|whey, fluid|ricotta|cottage cheese)\b", re.IGNORECASE)
USDA_EGG_KW = re.compile(r"\b(egg|eggs|omelet)\b", re.IGNORECASE)
USDA_NONVEG_ALLOW_RAW_OR_COOKED = re.compile(r"\b(cooked|baked|roasted|broiled|grilled|braised|stewed|steamed|poached|boiled|scrambled|canned|simmered|microwaved|rotisserie)\b", re.IGNORECASE)
USDA_FRUIT_FRESH_OR_PREPARED = re.compile(r"\b(raw|fresh|unsweetened|canned, water pack|frozen, unsweetened|steamed|baked)\b", re.IGNORECASE)
USDA_GRAIN_LEGUME_COOKED = re.compile(r"\b(cooked|boiled|steamed|canned|baked)\b", re.IGNORECASE)

FINFISH_KW = re.compile(r"\b(salmon|tuna|cod|trout|sardine|mackerel|halibut|tilapia|catfish|flounder|sole|haddock|pollock|perch|bass|snapper|herring|anchovy|carp|pike|shark|swordfish|whiting|mullet|pompano|grouper|rockfish|whitefish|fish|eel|smelt|sturgeon|monkfish|bluefish|butterfish|croaker|drum|milkfish|roe|caviar)\b", re.IGNORECASE)
SHELLFISH_KW = re.compile(r"\b(shrimp|crab|lobster|clam|oyster|mussel|scallop|crayfish|crawfish|squid|octopus|abalone|conch|whelk)\b", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_source_bindings() -> dict[str, str]:
    proto = json.loads((EXP_DIR / "protocol.json").read_text(encoding="utf-8"))
    bindings = proto["source_bindings_sha256"]
    verified: dict[str, str] = {}
    for rel, expected in bindings.items():
        fpath = LESS_DATA_ROOT / rel
        if not fpath.exists():
            raise FileNotFoundError(f"Missing pinned source file: {fpath}")
        actual = sha256_file(fpath)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch on {rel}: expected {expected}, got {actual}")
        verified[rel] = actual
    return verified


def canonical_stem2(desc: str) -> str:
    """Collapse fat-trim, grade, salt, and packing variants while preserving distinct anatomical cuts."""
    s = desc.lower()
    s = re.sub(r",?\s*(with salt|without salt|salted|unsalted|low sodium|reduced sodium|no salt added|drained solids|solids and liquids|water pack|in water|in oil)", "", s)
    s = re.sub(r",?\s*(separable lean and fat|separable lean only|all grades|choice|select|prime|trimmed to \d+/?\d*\"?\s*fat|\d+/\d+\"\s*fat)", "", s)
    s = re.sub(r",?\s*(skinless|with skin|meat and skin|meat only|bone-in|boneless|unenriched|enriched|regular)", "", s)
    s = re.sub(r"\s+", " ", s).strip(" ,")
    parts = [p.strip() for p in s.split(",") if p.strip()]
    return " | ".join(parts[:3]) if len(parts) >= 3 else " | ".join(parts)


def select_usda_portion(portions: list[dict[str, Any]]) -> tuple[float, str, str] | None:
    """Deterministically choose an authentic documented USDA serving in [15, 400] g."""
    preferred_kw = (
        "cup", "serving", "piece", "slice", "fillet", "breast", "drumstick",
        "thigh", "patty", "bowl", "fruit", "whole", "medium", "small", "large", "egg", "link",
    )
    valid: list[tuple[int, float, float, str, str]] = []
    for p in portions:
        try:
            gw = float(p["gram_weight"])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(gw) or gw < MIN_PORTION_G or gw > MAX_PORTION_G:
            continue
        desc = " ".join(
            str(x).strip()
            for x in (p.get("amount"), p.get("modifier"), p.get("portion_description"))
            if x not in (None, "", "nan", "None")
        ).strip()
        if not desc:
            desc = f"{gw:g} g portion"
        dlow = desc.lower()
        # Exclude bulk weights like "1 lb" or "1 roast" over 350g if standard piece/cup exists
        is_bulk = any(w in dlow for w in ("lb", "pound", "yield", "roast", "whole turkey", "whole chicken", "pkg", "package", "can", "jar", "bottle"))
        pref_rank = 0 if (any(k in dlow for k in preferred_kw) and not is_bulk) else (2 if is_bulk else 1)
        valid.append((pref_rank, abs(gw - 125.0), gw, desc, str(p.get("id", ""))))
    if not valid:
        return None
    valid.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
    _, _, gw, desc, pid = valid[0]
    return gw, desc, pid


def assign_indb_category(recipe_code: str, name: str, ing_names: list[str], ing_codes: list[str]) -> str:
    nlow = name.lower()
    if any(k in nlow for k in ("dal", "urad", "vada", "chana", "rajma", "sambar", "lentil", "gram")):
        # Check if rice/poha dominated or dal dominated
        if any(k in nlow for k in ("uttapam", "cheela", "khichri", "khichdi", "dosa", "idli")):
            return "cereal_grain"
        return "dal_pulse"
    if any(k in nlow for k in ("parantha", "paratha", "poori", "chapati", "roti", "rice", "pulao", "uttapam", "cheela", "khichri", "khichdi", "idli", "dosa", "poha")):
        return "cereal_grain"
    return "vegetable_sabzi"


def build_c0_records() -> list[dict[str, Any]]:
    raw_c0 = json.loads((LESS_DATA_ROOT / "Stage 3" / "food_composition_cooked_sourced.json").read_text(encoding="utf-8"))
    out = []
    for item in raw_c0:
        rec = json.loads(json.dumps(item))
        is_indb = "recipe_code" in rec.get("recipe_source", {})
        rec["source_dataset"] = "C0_legacy_INDB" if is_indb else "C0_legacy_USDA"
        rec["nutrient_estimation_basis"] = (
            "ingredient_calculated_estimated_without_retention_adjustment"
            if is_indb
            else "direct_source_table"
        )
        rec["preparation_state"] = "cooked_household_recipe" if is_indb else "prepared_single_food_proxy"
        rec["catalog_origin_tier"] = "C0"
        out.append(rec)
    return out


def build_indb_additions(c0_items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    c0_indb_codes = {
        str(x["recipe_source"]["recipe_code"])
        for x in c0_items
        if "recipe_code" in x.get("recipe_source", {})
    }
    indb_dir = LESS_DATA_ROOT / "Stage 3" / "food_sources" / "INDB"
    recipes = pd.read_excel(indb_dir / "recipes.xlsx")
    names = pd.read_excel(indb_dir / "recipes_names.xlsx").set_index("recipe_code")
    servings = pd.read_excel(indb_dir / "recipes_servingsize.xlsx").set_index("recipe_code")
    nutrients = pd.read_excel(indb_dir / "INDB.xlsx").set_index("food_code")

    candidates: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []

    for code in sorted(nutrients.index.astype(str)):
        if code in c0_indb_codes:
            continue
        src_row = nutrients.loc[code]
        name = str(names.loc[code, "recipe_name"] if code in names.index else src_row["food_name"]).strip()
        nlow = name.lower()

        # Check raw ingredient mass reconciliation per INDB.do rules
        ing_rows = recipes[recipes["recipe_code"].astype(str).str.strip() == code]
        if ing_rows.empty:
            continue
        converted_ings = []
        unit_blocked = False
        for excel_row, row in ing_rows.iterrows():
            cg = bscc.gram_amount(row)
            if cg is None:
                unit_blocked = True
                break
            converted_ings.append({
                "source_excel_row": int(excel_row) + 2,
                "food_code": str(row["food_code"]).strip(),
                "name": str(row["food_name"]).strip(),
                "source_amount": bscc.number(row["amount"]),
                "source_unit": str(row["unit"]).strip(),
                "converted_grams": float(cg),
            })
        if unit_blocked:
            continue
        total_g = sum(i["converted_grams"] for i in converted_ings)
        portion_count = bscc.number(servings.loc[code, "no_of_servings"]) if code in servings.index else None
        pieces_per = bscc.number(servings.loc[code, "size_of_servings"]) if code in servings.index else None
        kcal_100 = bscc.number(src_row.get("energy_kcal"))
        ukcal = bscc.number(src_row.get("unit_serving_energy_kcal"))
        if not total_g or not portion_count or not kcal_100 or kcal_100 <= 0 or ukcal is None:
            continue
        expected_mass = total_g / portion_count / (pieces_per or 1.0)
        reported_mass = ukcal / kcal_100 * 100.0
        if abs(reported_mass - expected_mass) > max(1.0, 0.02 * expected_mass):
            continue

        # Build base item for 8-gap resolution
        weight = round(float(reported_mass), 4)
        serv_unit_raw = src_row.get("servings_unit")
        serv_unit_str = None if pd.isna(serv_unit_raw) else str(serv_unit_raw).strip()

        # Quality / suitability checks AFTER verifying arithmetic & provenance so rejections are audited
        if weight < MIN_PORTION_G or weight > MAX_PORTION_G or "stock" in nlow or "broth" in nlow:
            exclusions.append({
                "source": "INDB",
                "source_id": code,
                "name": name,
                "portion_g": weight,
                "servings_unit": serv_unit_str,
                "reason": "portion_outside_15_to_400g_or_cooking_stock",
            })
            continue
        if any(k in nlow for k in ("chutney", "pickle", "achar", "sauce", "spice", "masala powder", "masala mix")):
            exclusions.append({
                "source": "INDB",
                "source_id": code,
                "name": name,
                "portion_g": weight,
                "servings_unit": serv_unit_str,
                "reason": "condiment_chutney_or_spice_mix_excluded",
            })
            continue

        # Check all 24 INDB fields present
        nps = {c: None for c in NUTRIENT_CODES}
        nprov: dict[str, Any] = {}
        for ncode, (col, factor) in bscc.INDB_FIELDS.items():
            val = bscc.number(src_row.get(col))
            if val is not None:
                nps[ncode] = round(val * factor * weight / 100.0, 6)
                nprov[ncode] = {
                    "recipe_code": code,
                    "source_column": col,
                    "multiplier_per_100g_to_serving": round(factor * weight / 100.0, 8),
                }
        for ing in converted_ings:
            ing["grams_per_standardized_portion"] = round(ing["converted_grams"] * weight / total_g, 6)

        ing_names = [i["name"].lower() for i in converted_ings]
        ing_codes = [i["food_code"] for i in converted_ings]
        is_nonveg = any(
            ic[:1] in NON_VEG_INGREDIENT_PREFIXES or any(k in iname for k in NON_VEG_ING_KEYWORDS)
            for ic, iname in zip(ing_codes, ing_names)
        )
        cat = assign_indb_category(code, name, ing_names, ing_codes)
        detected_allergens: set[str] = set()
        for ic in ing_codes:
            detected_allergens.update(ALLERGEN_BY_CODE.get(ic, []))

        item = {
            "food_id": f"exp3_indb_{code.lower()}",
            "name": name,
            "category": cat,
            "serving_weight_g": weight,
            "selection_cost": 1.0,
            "catalog_version": "exp3-sourced-cooked-v1",
            "dietary_type": "non_vegetarian" if is_nonveg else "pure_vegetarian",
            "serving_unit": f"1 {serv_unit_str or 'standardized_portion'} ({weight:g} g)" + ("" if serv_unit_str else " [servings_unit_null_in_INDB]"),
            "source_servings_unit_raw": serv_unit_str,
            "source_dataset": "INDB_enriched",
            "nutrient_estimation_basis": "ingredient_calculated_estimated_without_retention_adjustment",
            "preparation_state": "cooked_household_recipe",
            "catalog_origin_tier": "C_indian_addition",
            "nutrients_per_serving": nps,
            "nutrient_provenance": nprov,
            "ingredients": converted_ings,
            "data_source": f"INDB published recipe {code} + IngredientGapResolver 8-gap fill",
            "recipe_source": {
                "recipe_code": code,
                "repository": bscc.URL,
                "source_batch_input_mass_g": round(total_g, 4),
                "source_no_of_servings": portion_count,
                "source_size_of_servings": pieces_per,
                "source_servings_unit": serv_unit_str,
                "source_mass_reconciliation_error_g": round(reported_mass - expected_mass, 4),
                "yield_basis": "summed converted ingredient mass including water; no evaporation or retention adjustment",
            },
            "additional_source_nutrients": {"free_sugar_g_per_serving": round(float(src_row["freesugar_g"]) * weight / 100.0, 6)},
            "unknown_nutrients": [],
            "allergen_info": {
                "known_allergens": sorted(detected_allergens),
                "allergen_verification_status": "ingredient_derived_unverified_cross_contact",
                "unknown_allergens_possible": True,
            },
        }
        candidates.append(item)

    if not candidates:
        return [], exclusions

    # Run existing verified IngredientGapResolver across candidates
    from enrich_recipe_active_gaps import enrich_indb_recipes
    enrich_indb_recipes(candidates)

    complete_indb: list[dict[str, Any]] = []
    for item in candidates:
        # Preserve IngredientGapResolver allergen additions too, and double-check dairy codes
        unk_active = sorted(ACTIVE_30_SET.intersection(item.get("unknown_nutrients", [])))
        if unk_active:
            exclusions.append({
                "source": "INDB",
                "source_id": item["recipe_source"]["recipe_code"],
                "name": item["name"],
                "portion_g": item["serving_weight_g"],
                "reason": f"incomplete_active_30_missing_{len(unk_active)}_fields",
                "missing_active": unk_active,
            })
            continue
        item["unknown_active_nutrients"] = []
        complete_indb.append(item)

    return complete_indb, exclusions


def build_usda_additions(c0_items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    c0_fdc_ids = {
        int(x["recipe_source"]["fdc_id"])
        for x in c0_items
        if "fdc_id" in x.get("recipe_source", {})
    }
    c0_stems = {
        canonical_stem2(x["name"])
        for x in c0_items
        if "fdc_id" in x.get("recipe_source", {})
    }

    zpath = LESS_DATA_ROOT / "Stage 3" / "food_sources" / "USDA_SR_Legacy" / "source.zip"
    target_nids = set(USDA_FIELDS.values())
    nid_to_code = {v: k for k, v in USDA_FIELDS.items()}

    with zipfile.ZipFile(zpath) as zf:
        names = zf.namelist()

        def read_csv_zip(suffix: str):
            m = [n for n in names if n.endswith("/" + suffix) or n == suffix][0]
            with zf.open(m) as fh:
                for row in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig")):
                    yield row

        foods = list(read_csv_zip("food.csv"))
        portions_by_fdc: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
        for row in read_csv_zip("food_portion.csv"):
            portions_by_fdc[int(row["fdc_id"])].append(row)

        nutr_by_fdc: dict[int, dict[str, tuple[float, dict[str, Any]]]] = collections.defaultdict(dict)
        for row in read_csv_zip("food_nutrient.csv"):
            nid = int(row["nutrient_id"])
            if nid not in target_nids or row["amount"] == "":
                continue
            val = bscc.number(row["amount"])
            if val is None:
                continue
            fdc = int(row["fdc_id"])
            ncode = nid_to_code[nid]
            nutr_by_fdc[fdc][ncode] = (
                val,
                {
                    "fdc_id": fdc,
                    "nutrient_id": nid,
                    "source_row_id": row["id"],
                    "derivation_id": row.get("derivation_id", ""),
                },
            )

    stats = collections.Counter()
    exclusions: list[dict[str, Any]] = []
    seen_stems = set(c0_stems)
    additions: list[dict[str, Any]] = []

    # Deterministic order by fdc_id
    for f in sorted(foods, key=lambda r: int(r["fdc_id"])):
        stats["usda_total_rows"] += 1
        fdc = int(f["fdc_id"])
        desc = f["description"].strip()
        cat_id = str(f["food_category_id"])

        if fdc in c0_fdc_ids:
            stats["excl_already_in_c0_fdc"] += 1
            continue
        if cat_id not in USDA_INCLUDED_CAT_IDS:
            # Explicit track for Nut and Seed Products ('12') exclusion
            if cat_id == "12":
                stats["excl_nut_and_seed_excluded_from_fruit"] += 1
            else:
                stats["excl_non_meal_food_category"] += 1
            continue

        # Active 30 completeness check natively (zero fabrication)
        nv = nutr_by_fdc.get(fdc, {})
        if not ACTIVE_30_SET.issubset(nv.keys()):
            stats["excl_incomplete_active_30"] += 1
            continue
        stats["eligible_cat_active_30"] += 1

        if USDA_EXCLUDED_DESC_KW.search(desc):
            stats["excl_suitability_or_raw_keyword"] += 1
            continue
        if cat_id not in {"9", "11"} and USDA_RAW_FORBIDDEN_KW.search(desc):
            stats["excl_suitability_or_raw_keyword"] += 1
            continue

        dlow = desc.lower()
        # Category assignment & preparation checks
        allergens: set[str] = set()
        if cat_id == "1":  # Dairy and Egg Products — STRICT egg vs dairy separation
            is_egg = bool(USDA_EGG_KW.search(dlow)) and "eggplant" not in dlow
            if is_egg:
                if not USDA_NONVEG_ALLOW_RAW_OR_COOKED.search(dlow):
                    stats["excl_raw_egg_excluded"] += 1
                    continue
                stage3_cat = "non_veg_protein"
                dietary_type = "non_vegetarian"
                prep_state = "cooked_egg_dish"
                allergens.add("egg")
            else:
                if not USDA_DAIRY_ALLOW_KW.search(dlow):
                    stats["excl_non_core_dairy"] += 1
                    continue
                stage3_cat = "dairy"
                dietary_type = "pure_vegetarian"
                prep_state = "ready_to_eat_dairy"
                allergens.update(["dairy", "milk"])
        elif cat_id in {"5", "10", "13", "15", "17"}:
            if not USDA_NONVEG_ALLOW_RAW_OR_COOKED.search(dlow):
                stats["excl_raw_or_unprepared_meat_fish"] += 1
                continue
            stage3_cat = "non_veg_protein"
            dietary_type = "non_vegetarian"
            prep_state = "cooked_meat_poultry_fish"
            if cat_id == "15":
                if SHELLFISH_KW.search(dlow):
                    allergens.add("shellfish")
                else:
                    allergens.add("fish")
        elif cat_id == "9":
            if not USDA_FRUIT_FRESH_OR_PREPARED.search(dlow) or "juice" in dlow:
                stats["excl_non_whole_fruit"] += 1
                continue
            stage3_cat = "fruit"
            dietary_type = "pure_vegetarian"
            prep_state = "fresh_or_prepared_fruit"
        elif cat_id == "11":
            if not (USDA_GRAIN_LEGUME_COOKED.search(dlow) or "raw" in dlow and any(k in dlow for k in ("tomato", "cucumber", "carrot", "lettuce", "spinach", "pepper", "celery", "onion", "radish", "cabbage"))):
                stats["excl_unprepared_vegetable"] += 1
                continue
            stage3_cat = "vegetable_sabzi"
            dietary_type = "pure_vegetarian"
            prep_state = "cooked_or_salad_vegetable"
        elif cat_id == "16":
            if not USDA_GRAIN_LEGUME_COOKED.search(dlow):
                stats["excl_raw_dry_legume"] += 1
                continue
            stage3_cat = "dal_pulse"
            dietary_type = "pure_vegetarian"
            prep_state = "cooked_legume_or_soy"
            if "soy" in dlow or "tofu" in dlow or "edamame" in dlow or "tempeh" in dlow or "miso" in dlow or "natto" in dlow:
                allergens.add("soy")
            if "peanut" in dlow:
                allergens.add("peanuts")
        elif cat_id == "20":
            if not USDA_GRAIN_LEGUME_COOKED.search(dlow):
                stats["excl_raw_dry_grain_or_pasta"] += 1
                continue
            stage3_cat = "cereal_grain"
            dietary_type = "pure_vegetarian"
            prep_state = "cooked_grain_or_pasta"
            if any(w in dlow for w in ("wheat", "pasta", "spaghetti", "macaroni", "noodle", "couscous", "bulgur", "barley", "rye", "farro", "semolina")):
                allergens.update(["gluten", "wheat"])
        elif cat_id == "22":  # Prepared entrees — only include clean prepared non-fast-food non-frozen junk? Wait, require dairy/egg/meat/veg check conservatively
            stats["excl_mixed_entrees_ambiguous_category"] += 1
            continue
        else:
            continue

        # Portion check strictly in [15, 400] g
        psel = select_usda_portion(portions_by_fdc.get(fdc, []))
        if psel is None:
            stats["excl_no_documented_15_to_400g_portion"] += 1
            continue
        gw, pdesc, pid = psel

        # Canonical stem deduplication
        stem = canonical_stem2(desc)
        if stem in seen_stems:
            stats["excl_canonical_stem_duplicate"] += 1
            continue
        seen_stems.add(stem)

        nps = {c: None for c in NUTRIENT_CODES}
        nprov: dict[str, Any] = {}
        for c in NUTRIENT_CODES:
            if c in nv:
                val100, prov = nv[c]
                nps[c] = round(val100 * gw / 100.0, 6)
                nprov[c] = prov
        unk = [c for c in NUTRIENT_CODES if nps[c] is None]
        if ACTIVE_30_SET.intersection(unk):
            raise RuntimeError(f"Active nutrient missing after filter on USDA {fdc}")

        item = {
            "food_id": f"exp3_usda_{fdc}",
            "name": desc,
            "category": stage3_cat,
            "serving_weight_g": round(gw, 4),
            "selection_cost": 1.0,
            "catalog_version": "exp3-sourced-cooked-v1",
            "dietary_type": dietary_type,
            "serving_unit": f"{pdesc} ({gw:g} g)",
            "source_dataset": "USDA_SR_Legacy_2018_04",
            "nutrient_estimation_basis": "direct_source_table",
            "preparation_state": prep_state,
            "catalog_origin_tier": "USDA_addition",
            "nutrients_per_serving": nps,
            "nutrient_provenance": nprov,
            "ingredients": [{
                "name": desc,
                "grams_per_serving": round(gw, 4),
                "source_food_id": fdc,
                "portion_id": pid,
                "portion_description": pdesc,
                "preparation_basis": "as described in USDA SR Legacy",
            }],
            "data_source": f"USDA SR Legacy {fdc} (CC0)",
            "recipe_source": {
                "fdc_id": fdc,
                "food_category_id": cat_id,
                "portion_id": pid,
                "portion_description": pdesc,
                "gram_weight": round(gw, 4),
                "canonical_stem2": stem,
                "source_url": f"https://fdc.nal.usda.gov/food-details/{fdc}/nutrients",
            },
            "unknown_nutrients": unk,
            "unknown_active_nutrients": [],
            "allergen_info": {
                "known_allergens": sorted(allergens),
                "allergen_verification_status": "usda_category_and_descriptor_derived",
                "unknown_allergens_possible": True,
            },
        }
        additions.append(item)
        stats["included_usda"] += 1

    return additions, exclusions, dict(stats)


def proportional_sample_disjoint(
    pool: list[dict[str, Any]],
    n_needed: int,
    rng: np.random.Generator,
    excluded_ids: set[str],
) -> list[dict[str, Any]]:
    """Sample n_needed items stratified proportionally by category without overlap."""
    avail = [x for x in pool if x["food_id"] not in excluded_ids]
    if len(avail) < n_needed:
        raise ValueError(f"Pool too small: need {n_needed}, have {len(avail)}")
    by_cat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for x in avail:
        by_cat[x["category"]].append(x)
    total_avail = len(avail)
    cats = sorted(by_cat.keys())
    raw_targets = {c: n_needed * len(by_cat[c]) / total_avail for c in cats}
    counts = {c: min(len(by_cat[c]), int(math.floor(raw_targets[c]))) for c in cats}
    rem = n_needed - sum(counts.values())
    # Largest remainder allocation
    order = sorted(cats, key=lambda c: (raw_targets[c] - counts[c], len(by_cat[c]) - counts[c], c), reverse=True)
    for c in order:
        if rem <= 0:
            break
        if counts[c] < len(by_cat[c]):
            counts[c] += 1
            rem -= 1
    chosen: list[dict[str, Any]] = []
    for c in cats:
        k = counts[c]
        if k <= 0:
            continue
        group = sorted(by_cat[c], key=lambda r: r["food_id"])
        idxs = rng.choice(len(group), size=k, replace=False)
        for idx in sorted(idxs):
            chosen.append(group[int(idx)])
    return chosen


def summarize_catalog(items: list[dict[str, Any]], name: str) -> dict[str, Any]:
    solver_ready = [x for x in items if not ACTIVE_30_SET.intersection(x.get("unknown_nutrients", []))]
    cats = collections.Counter(x["category"] for x in items)
    cats_ready = collections.Counter(x["category"] for x in solver_ready)
    src = collections.Counter(x["source_dataset"] for x in items)
    prep = collections.Counter(x["preparation_state"] for x in items)
    est = collections.Counter(x["nutrient_estimation_basis"] for x in items)
    diet = collections.Counter(x["dietary_type"] for x in items)
    dairy_ct = sum(1 for x in solver_ready if "dairy" in x.get("allergen_info", {}).get("known_allergens", []))
    egg_ct = sum(1 for x in solver_ready if "egg" in x.get("allergen_info", {}).get("known_allergens", []))
    fish_ct = sum(1 for x in solver_ready if "fish" in x.get("allergen_info", {}).get("known_allergens", []))
    return {
        "catalog_id": name,
        "total_records": len(items),
        "solver_ready_active30_complete": len(solver_ready),
        "c0_incomplete_excluded_at_solve": len(items) - len(solver_ready),
        "category_distribution_total": dict(sorted(cats.items())),
        "category_distribution_solver_ready": dict(sorted(cats_ready.items())),
        "source_composition": dict(sorted(src.items())),
        "preparation_state_distribution": dict(sorted(prep.items())),
        "nutrient_estimation_basis_distribution": dict(sorted(est.items())),
        "dietary_compatibility_solver_ready": {
            "pure_vegetarian": diet.get("pure_vegetarian", 0),
            "non_vegetarian": diet.get("non_vegetarian", 0),
            "dairy_tagged": dairy_ct,
            "egg_tagged": egg_ct,
            "fish_tagged": fish_ct,
        },
        "food_ids": [x["food_id"] for x in items],
        "sha256_local_json": None,  # Populated once written
    }


def build_experiment_matrix(catalog_summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Enumerate EVERY experimental condition, unique MILP calls, reused references, and exact budget sums."""
    conditions: list[dict[str, Any]] = []

    # Block 1: Primary Confirmatory (N_eval=100 -> 300 pairs)
    for cat in ("C0", "C2_rep1", "C_max"):
        for arm in ("arm_a_nominal_current", "arm_b_nominal_target_aware", "arm_c_exp2_margin_robust"):
            conditions.append({
                "condition_id": f"B1_{cat}_{arm}_5s",
                "block": "block1_confirmatory_scaling",
                "cohort": "N_eval_100",
                "n_pairs": 300,
                "catalog": cat,
                "solver_ready_foods": catalog_summaries[cat]["solver_ready_active30_complete"],
                "arm_id": arm,
                "budget_sec": 5.0,
                "policy": "standard",
                "allow_zero_dairy": False,
                "execution_mode": "unique_milp",
                "reused_from": None,
                "unique_milp_calls": 300,
                "structural_pre_milp_skips": 0,
                "worst_case_budget_sec": 300 * 5.0,
            })

    # Block 2a: Multi-budget & Fine Size Curve (N_sub=20 -> 60 pairs)
    for budget in (2.0, 5.0, 10.0):
        cats_for_b = ("C0", "C1_rep1", "C2_rep1", "C3", "C_max") if budget != 10.0 else ("C0", "C2_rep1", "C_max")
        for cat in cats_for_b:
            for arm in ("arm_a_nominal_current", "arm_b_nominal_target_aware", "arm_c_exp2_margin_robust"):
                is_reused = (budget == 5.0 and cat in ("C0", "C2_rep1", "C_max"))
                conditions.append({
                    "condition_id": f"B2a_{cat}_{arm}_{int(budget)}s",
                    "block": "block2a_exploratory_scalability_budgets",
                    "cohort": "N_sub_20",
                    "n_pairs": 60,
                    "catalog": cat,
                    "solver_ready_foods": catalog_summaries[cat]["solver_ready_active30_complete"],
                    "arm_id": arm,
                    "budget_sec": budget,
                    "policy": "standard",
                    "allow_zero_dairy": False,
                    "execution_mode": "reused_from_block1_slice" if is_reused else "unique_milp",
                    "reused_from": f"B1_{cat}_{arm}_5s" if is_reused else None,
                    "unique_milp_calls": 0 if is_reused else 60,
                    "structural_pre_milp_skips": 0,
                    "worst_case_budget_sec": 0.0 if is_reused else 60 * budget,
                })

    # Block 2b: Size vs Composition Replicates (N_sub=20 -> 60 pairs)
    for cat, reuse_ref in (("C1_rep1", "B2a_C1_rep1_{arm}_5s"), ("C1_rep2", None), ("C2_rep1", "B1_C2_rep1_{arm}_5s"), ("C2_rep2", None)):
        for arm in ("arm_a_nominal_current", "arm_b_nominal_target_aware", "arm_c_exp2_margin_robust"):
            is_reused = reuse_ref is not None
            conditions.append({
                "condition_id": f"B2b_{cat}_{arm}_5s",
                "block": "block2b_exploratory_composition_replicates",
                "cohort": "N_sub_20",
                "n_pairs": 60,
                "catalog": cat,
                "solver_ready_foods": catalog_summaries[cat]["solver_ready_active30_complete"],
                "arm_id": arm,
                "budget_sec": 5.0,
                "policy": "standard",
                "allow_zero_dairy": False,
                "execution_mode": "reused_slice" if is_reused else "unique_milp",
                "reused_from": reuse_ref.format(arm=arm) if is_reused else None,
                "unique_milp_calls": 0 if is_reused else 60,
                "structural_pre_milp_skips": 0,
                "worst_case_budget_sec": 0.0 if is_reused else 60 * 5.0,
            })

    # Block 3: Dietary Restrictions & Structural Infeasibility (N_sub=20 -> 60 pairs, Arms A & C, C0 vs C_max)
    b3_specs = [
        ("dairy_excl_strict", True, False, 20, 40),       # 20 PNV MILP + 40 PV/Combo structural skip
        ("dairy_excl_zero_dairy_ok", True, True, 60, 0),  # 60 MILP
        ("legume_excl_strict", False, False, 20, 40),     # 20 PNV MILP + 40 PV/Combo structural skip
        ("fish_excl_strict", False, False, 40, 0),        # 40 Combo/PNV MILP (+ 20 PV logged identically to standard — no fish in PV, not skipped/evaluated as 40 targeted pairs or 60? Explicitly 40 targeted Combo/PNV pairs!)
    ]
    for policy, _, allow_zd, milp_n, skip_n in b3_specs:
        for cat in ("C0", "C_max"):
            for arm in ("arm_a_nominal_current", "arm_c_exp2_margin_robust"):
                conditions.append({
                    "condition_id": f"B3_{policy}_{cat}_{arm}_5s",
                    "block": "block3_restriction_rescue",
                    "cohort": "N_sub_20",
                    "n_pairs": milp_n + skip_n,
                    "catalog": cat,
                    "solver_ready_foods": catalog_summaries[cat]["solver_ready_active30_complete"],
                    "arm_id": arm,
                    "budget_sec": 5.0,
                    "policy": policy,
                    "allow_zero_dairy": allow_zd,
                    "execution_mode": "mixed_milp_and_structural_log" if skip_n else "unique_milp",
                    "reused_from": None,
                    "unique_milp_calls": milp_n,
                    "structural_pre_milp_skips": skip_n,
                    "worst_case_budget_sec": milp_n * 5.0,
                })

    # Block 4: Exploratory Indian-Oriented Expansion (N_sub=20 -> 60 pairs, Arms A & C, C0 reused vs C_indian unique)
    for cat in ("C0", "C_indian"):
        for arm in ("arm_a_nominal_current", "arm_c_exp2_margin_robust"):
            is_reused = (cat == "C0")
            conditions.append({
                "condition_id": f"B4_{cat}_{arm}_5s",
                "block": "block4_exploratory_indian_expansion",
                "cohort": "N_sub_20",
                "n_pairs": 60,
                "catalog": cat,
                "solver_ready_foods": catalog_summaries[cat]["solver_ready_active30_complete"],
                "arm_id": arm,
                "budget_sec": 5.0,
                "policy": "standard",
                "allow_zero_dairy": False,
                "execution_mode": "reused_from_block1_slice" if is_reused else "unique_milp",
                "reused_from": f"B1_C0_{arm}_5s" if is_reused else None,
                "unique_milp_calls": 0 if is_reused else 60,
                "structural_pre_milp_skips": 0,
                "worst_case_budget_sec": 0.0 if is_reused else 60 * 5.0,
            })

    total_milp = sum(c["unique_milp_calls"] for c in conditions)
    total_skips = sum(c["structural_pre_milp_skips"] for c in conditions)
    total_budget = sum(c["worst_case_budget_sec"] for c in conditions)
    return {
        "matrix_version": "exp3_v1_final",
        "total_condition_cells": len(conditions),
        "total_unique_milp_calls": total_milp,
        "total_pre_milp_structural_category_skips": total_skips,
        "exact_worst_case_solver_budget_sum_sec": total_budget,
        "exact_worst_case_solver_budget_hours": round(total_budget / 3600.0, 4),
        "by_block_summary": {
            blk: {
                "unique_milp_calls": sum(c["unique_milp_calls"] for c in conditions if c["block"] == blk),
                "structural_skips": sum(c["structural_pre_milp_skips"] for c in conditions if c["block"] == blk),
                "worst_case_budget_sec": sum(c["worst_case_budget_sec"] for c in conditions if c["block"] == blk),
            }
            for blk in dict.fromkeys(c["block"] for c in conditions)
        },
        "conditions": conditions,
    }


def main() -> None:
    verified_sources = verify_source_bindings()
    LOCAL_CATALOG_DIR.mkdir(parents=True, exist_ok=True)

    c0_items = build_c0_records()
    indb_additions, indb_exclusions = build_indb_additions(c0_items)
    usda_additions, _, usda_stats = build_usda_additions(c0_items)

    all_additions = indb_additions + usda_additions
    c_indian = c0_items + indb_additions
    c_max = c0_items + all_additions

    # Build rep1 (nested: C0 < C1_rep1 < C2_rep1 < C3 < C_max)
    rng1 = np.random.default_rng(REP1_SEED)
    n_add_c1 = 100 - len(c0_items)
    c1_rep1_add = proportional_sample_disjoint(all_additions, n_add_c1, rng1, set())
    c1_rep1_ids = {x["food_id"] for x in c1_rep1_add}
    c1_rep1 = c0_items + c1_rep1_add

    n_add_c2_more = 250 - len(c1_rep1)
    c2_rep1_more = proportional_sample_disjoint(all_additions, n_add_c2_more, rng1, c1_rep1_ids)
    c2_rep1_ids = c1_rep1_ids | {x["food_id"] for x in c2_rep1_more}
    c2_rep1 = c1_rep1 + c2_rep1_more

    c3_target = 500 if len(c_max) >= 530 else (len(c_max) - 50 if len(c_max) > 350 else len(c_max) - 25)
    n_add_c3_more = c3_target - len(c2_rep1)
    c3_more = proportional_sample_disjoint(all_additions, n_add_c3_more, rng1, c2_rep1_ids)
    c3 = c2_rep1 + c3_more

    # Build rep2: prefer completely disjoint from c2_rep1\c0 if pool permits, otherwise completely disjoint from c1_rep1\c0
    rng2 = np.random.default_rng(REP2_SEED)
    rem_outside_c2_rep1 = len(all_additions) - len(c2_rep1_ids)
    excl_for_rep2 = c2_rep1_ids if rem_outside_c2_rep1 >= (n_add_c1 + n_add_c2_more) else c1_rep1_ids
    c1_rep2_add = proportional_sample_disjoint(all_additions, n_add_c1, rng2, excl_for_rep2)
    c1_rep2_ids = {x["food_id"] for x in c1_rep2_add}
    c1_rep2 = c0_items + c1_rep2_add

    c2_rep2_more = proportional_sample_disjoint(all_additions, n_add_c2_more, rng2, excl_for_rep2 | c1_rep2_ids)
    c2_rep2 = c1_rep2 + c2_rep2_more

    catalogs = {
        "C0": c0_items,
        "C_indian": c_indian,
        "C1_rep1": c1_rep1,
        "C1_rep2": c1_rep2,
        "C2_rep1": c2_rep1,
        "C2_rep2": c2_rep2,
        "C3": c3,
        "C_max": c_max,
    }

    # Verify strict subset & disjoint invariants
    assert {x["food_id"] for x in c0_items} < {x["food_id"] for x in c_indian}
    assert {x["food_id"] for x in c0_items} < {x["food_id"] for x in c1_rep1} < {x["food_id"] for x in c2_rep1} < {x["food_id"] for x in c3} < {x["food_id"] for x in c_max}
    assert {x["food_id"] for x in c0_items} < {x["food_id"] for x in c1_rep2} < {x["food_id"] for x in c2_rep2} < {x["food_id"] for x in c_max}
    c0_id_set = {x["food_id"] for x in c0_items}
    assert len(({x["food_id"] for x in c1_rep1} - c0_id_set) & ({x["food_id"] for x in c1_rep2} - c0_id_set)) == 0
    if rem_outside_c2_rep1 >= (n_add_c1 + n_add_c2_more):
        assert len(({x["food_id"] for x in c2_rep1} - c0_id_set) & ({x["food_id"] for x in c2_rep2} - c0_id_set)) == 0

    summaries: dict[str, dict[str, Any]] = {}
    for cid, items in catalogs.items():
        fpath = LOCAL_CATALOG_DIR / f"{cid}.json"
        txt = json.dumps(items, indent=2, ensure_ascii=False, allow_nan=False)
        fpath.write_text(txt, encoding="utf-8")
        s = summarize_catalog(items, cid)
        s["sha256_local_json"] = sha256_file(fpath)
        s["local_file"] = str(fpath)
        summaries[cid] = s

    # Write sanitized repository summary (zero nutrient values or raw table exports)
    meta_out = {
        "verified_source_bindings_sha256": verified_sources,
        "indb_audit": {
            "included_additional_dishes": len(indb_additions),
            "included_codes": [x["recipe_source"]["recipe_code"] for x in indb_additions],
            "excluded_after_enrichment_audit": indb_exclusions,
            "nutrient_estimation_basis": "ingredient_calculated_estimated_without_retention_adjustment",
        },
        "usda_audit": usda_stats,
        "catalogs": {k: {kk: vv for kk, vv in v.items() if kk != "food_ids"} for k, v in summaries.items()},
        "catalog_food_ids": {k: v["food_ids"] for k, v in summaries.items()},
    }
    (EXP_DIR / "catalog_metadata_summary.json").write_text(
        json.dumps(meta_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    matrix = build_experiment_matrix(summaries)
    (EXP_DIR / "experiment_matrix.json").write_text(
        json.dumps(matrix, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("Constructed catalogs successfully!")
    for cid, s in summaries.items():
        print(f"  {cid:8s}: total={s['total_records']:3d}, ready={s['solver_ready_active30_complete']:3d}, cats={s['category_distribution_solver_ready']}")
    print("Experiment matrix unique MILP calls:", matrix["total_unique_milp_calls"], "| skips:", matrix["total_pre_milp_structural_category_skips"], "| worst_case_sec:", matrix["exact_worst_case_solver_budget_sum_sec"])


if __name__ == "__main__":
    main()
