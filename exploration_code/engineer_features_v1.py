"""Feature engineering, version 1.

Reads input_data/train.csv and input_data/test.csv, adds the engineered
columns below, and writes engineered_data/train_engineered_v1.csv and
engineered_data/test_engineered_v1.csv. All original columns are kept.

New columns
-----------
cpi_factor_2005          CPI(2005) / CPI(year DateReported). Multiply a cost
                         stated in report-year dollars by this to get 2005 dollars.
init_cost_adjusted       InitialIncurredCalimsCost in 2005 dollars. The initial
                         estimate is assumed to be made in the year the claim
                         was reported.
final_cost_adj           UltimateIncurredClaimCost in 2005 dollars, using the same
                         report-year factor (train only; test has no target).
net_change_cost          final_cost_adj - init_cost_adjusted (train only).
weekly_wages_adj         WeeklyWages in 2005 dollars, using the CPI of the accident
                         year (wages are earned at the time of the accident).
severity               init_cost_adjusted / (WeeklyWages * cpi_factor_2005):
                         weeks of wages the initial estimate represents. Both
                         are converted with the same factor, so this equals the
                         unadjusted ratio InitialIncurredCalimsCost / WeeklyWages.
round_number_flag        1 if the unadjusted initial estimate is a multiple of 500.
reporting_delay          Whole days from accident date to report date.
part_time_hours_mismatch_flag
                         1 if PartTimeFullTime = P with >= 35 hours/week, or
                         F with < 35 hours/week (ABS full-time threshold).
total_dependents         DependentChildren + DependentsOther (uncapped).
body_part                Body-part group mentioned first in ClaimDescription.
injury_type              Most severe injury-nature group mentioned (priority order
                         in INJURY_TYPES), so e.g. "FRACTURE ... PAIN" -> fracture.
cause                    Cause/mechanism group mentioned first in ClaimDescription.
side                     left / right / both / none.
n_injuries               Number of distinct body-part groups mentioned.

Keyword columns are "none" when no keyword from that group appears.

Run from anywhere:  python exploration_code/engineer_features_v1.py
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "input_data"
OUT_DIR = PROJECT_DIR / "engineered_data"

BASE_YEAR = 2005
FULL_TIME_HOURS = 35  # ABS: full-time = usually works 35+ hours per week
ROUND_MULTIPLE = 500

# Australian CPI, all groups, quarterly index (index base: September 2025 = 100).
# Source: Reserve Bank of Australia statistical table G1 "Consumer Price
# Inflation", series GCPIAG (ABS / RBA), file g01hist.xlsx, publication date
# 29-Oct-2026: https://www.rba.gov.au/statistics/tables/xls/g01hist.xlsx
# Only ratios are used, so the index base does not matter.
CPI_QUARTERLY = {  # year: (Mar, Jun, Sep, Dec)
    1988: (33.63, 34.21, 34.87, 35.57),
    1989: (35.91, 36.80, 37.65, 38.35),
    1990: (39.01, 39.63, 39.94, 40.98),
    1991: (40.90, 40.98, 41.21, 41.60),
    1992: (41.60, 41.48, 41.52, 41.71),
    1993: (42.10, 42.25, 42.45, 42.53),
    1994: (42.68, 42.99, 43.26, 43.61),
    1995: (44.34, 44.92, 45.46, 45.81),
    1996: (46.00, 46.31, 46.43, 46.51),
    1997: (46.58, 46.47, 46.28, 46.39),
    1998: (46.51, 46.78, 46.91, 47.11),
    1999: (47.08, 47.29, 47.72, 47.97),
    2000: (48.40, 48.77, 50.59, 50.76),
    2001: (51.30, 51.73, 51.87, 52.35),
    2002: (52.82, 53.20, 53.56, 53.92),
    2003: (54.62, 54.62, 54.93, 55.22),
    2004: (55.71, 55.97, 56.20, 56.63),
    2005: (57.01, 57.35, 57.92, 58.22),
    2006: (58.72, 59.65, 60.18, 60.11),
    2007: (60.16, 60.90, 61.32, 61.89),
}
# Annual index = average of the four quarterly index numbers (ABS convention).
CPI_ANNUAL = {year: float(np.mean(q)) for year, q in CPI_QUARTERLY.items()}

# ---------------------------------------------------------------------------
# Keyword dictionaries: group -> words/phrases (matched as whole words,
# upper case, after collapsing whitespace).
# ---------------------------------------------------------------------------
BODY_PARTS = {
    "eye": ["EYE", "EYES", "CORNEA", "EYELID", "EYEBROW"],
    "head_face": ["HEAD", "FACE", "FOREHEAD", "SKULL", "SCALP", "JAW", "NOSE",
                  "MOUTH", "LIP", "LIPS", "TOOTH", "TEETH", "EAR", "EARS",
                  "CHIN", "CHEEK", "TEMPLE"],
    "neck": ["NECK", "CERVICAL", "WHIPLASH"],
    "shoulder": ["SHOULDER", "SHOULDERS", "ROTATOR CUFF"],
    "back": ["BACK", "SPINE", "LUMBAR", "THORACIC", "COCCYX", "TAILBONE"],
    "chest_trunk": ["CHEST", "RIB", "RIBS", "ABDOMEN", "ABDOMINAL", "STOMACH",
                    "GROIN", "INGUINAL", "PELVIS", "BUTTOCK", "BUTTOCKS", "TRUNK", "TORSO"],
    "arm": ["ARM", "ARMS", "FOREARM", "FOREARMS", "BICEP", "BICEPS",
            "TRICEP", "TRICEPS"],
    "elbow": ["ELBOW", "ELBOWS"],
    "wrist": ["WRIST", "WRISTS"],
    "hand": ["HAND", "HANDS", "PALM"],
    "finger_thumb": ["FINGER", "FINGERS", "THUMB", "THUMBS", "FINGERTIP",
                     "KNUCKLE", "KNUCKLES", "FINGERNAIL", "INDEX"],
    "hip": ["HIP", "HIPS"],
    "leg": ["LEG", "LEGS", "THIGH", "CALF", "SHIN", "HAMSTRING", "HAMSTRINGS"],
    "knee": ["KNEE", "KNEES", "KNEECAP"],
    "ankle": ["ANKLE", "ANKLES", "ACHILLES"],
    "foot_toe": ["FOOT", "FEET", "HEEL", "TOE", "TOES", "SOLE"],
}

# Ordered from most to least severe; the first group that appears wins.
INJURY_TYPES = {
    "fracture": ["FRACTURE", "FRACTURED", "FRACTURES", "BROKEN", "BREAK"],
    "dislocation": ["DISLOCATION", "DISLOCATED", "SUBLUXATION"],
    "amputation": ["AMPUTATION", "AMPUTATED", "SEVERED"],
    "crush": ["CRUSH", "CRUSHED", "CRUSHING"],
    "hernia": ["HERNIA"],
    "burn": ["BURN", "BURNS", "BURNT", "BURNED", "SCALD", "SCALDED",
             "WELDING FLASH", "FLASH BURN"],
    "tear_rupture": ["TORN", "TEAR", "RUPTURE", "RUPTURED"],
    "laceration": ["LACERATION", "LACERATIONS", "LACERATED", "CUT", "CUTS",
                   "GASH", "WOUND"],
    "puncture": ["PUNCTURE", "PUNCTURED", "PIERCED", "NEEDLESTICK"],
    "inflammation_overuse": ["TENDONITIS", "TENDINITIS", "SYNOVITIS",
                             "BURSITIS", "EPICONDYLITIS", "TENOSYNOVITIS",
                             "CARPAL TUNNEL", "RSI", "INFLAMMATION",
                             "INFLAMED", "TENNIS ELBOW"],
    "sprain": ["SPRAIN", "SPRAINED", "SPRAINS", "TWISTED", "ROLLED"],
    "strain": ["STRAIN", "STRAINED", "STRAINS", "STRAINING", "WHIPLASH",
               "PULLED MUSCLE", "PULLED MUSCLES"],
    "soft_tissue": ["SOFT TISSUE"],
    "foreign_body": ["FOREIGN BODY", "FOREIGN BODIES", "PARTICLE",
                     "PARTICLES", "SPLINTER"],
    "contusion": ["BRUISED", "BRUISING", "BRUISE", "BRUISES", "CONTUSION",
                  "SWELLING", "SWOLLEN"],
    "abrasion": ["ABRASION", "ABRASIONS", "GRAZE", "GRAZED", "GRAZES"],
    "dermatitis_infection": ["DERMATITIS", "INFECTION", "INFECTED", "RASH",
                             "ALLERGIC", "REACTION", "IRRITATION"],
    "bite_sting": ["BITE", "BITTEN", "STING", "STUNG"],
    "psychological": ["STRESS", "ANXIETY", "DEPRESSION", "PSYCHOLOGICAL",
                      "TRAUMA"],
    "pain_unspecified": ["PAIN", "SORE", "SORENESS", "ACHE", "ACHING",
                         "INJURY", "INJURED"],
}

CAUSES = {
    "manual_handling": ["LIFTING", "LIFTED", "LIFT", "CARRYING", "CARRIED",
                        "PUSHING", "PUSHED", "PULLING", "PULLED", "MOVING",
                        "HANDLING", "BENDING", "REACHING", "TWISTING",
                        "TWISTED", "LOADING", "UNLOADING", "HOLDING", "PICKING UP",
                        "DIGGING", "SHOVELLING", "EMPTYING", "SHIFTING",
                        "STACKING", "CLEANING", "SCRUBBING", "MOPPING"],
    "slip_trip_fall": ["FELL", "FALL", "FALLING", "FALLEN", "SLIPPED", "SLIP",
                       "SLIPPING", "TRIPPED", "TRIP", "TRIPPING", "STUMBLED",
                       "STEPPED", "LOST FOOTING", "MISSED STEP"],
    "struck_by_against": ["STRUCK", "HIT", "BUMPED", "KNOCKED", "BANGED",
                          "COLLIDED", "SHARP EDGE"],
    "caught_in_between": ["CAUGHT", "JAMMED", "TRAPPED", "PINCHED", "SQUASHED"],
    "tool_machinery": ["KNIFE", "GRINDER", "GRINDING", "DRILL", "DRILLING",
                       "SAW", "HAMMER", "MACHINE", "BLADE", "CUTTING",
                       "WELDING", "NAIL GUN", "ANGLE GRINDER", "GUILLOTINE"],
    "vehicle": ["VEHICLE", "MOTOR", "CAR", "TRUCK", "FORKLIFT", "MVA",
                "TRAILER", "VAN", "BUS", "MOTORCYCLE",
                "MOTORBIKE"],
    "repetitive": ["REPETITIVE", "REPETITION", "OVERUSE", "KEYBOARD", "TYPING"],
    "assault_patient": ["ASSAULT", "ASSAULTED", "ATTACKED", "PUNCHED", "KICKED",
                        "PATIENT", "RESIDENT", "CLIENT", "AGGRESSIVE"],
    "animal_insect": ["DOG", "SPIDER", "INSECT", "BEE", "WASP", "SNAKE",
                      "ANIMAL", "HORSE", "CAT", "ANT"],
    "heat_chemical": ["HOT", "CHEMICAL", "ACID", "STEAM", "OIL", "FIRE",
                      "FLASH", "CAUSTIC", "FUMES"],
    "airborne_material": ["DUST", "AIR", "WIND", "SWARF", "DEBRIS", "FLYING"],
}

NONE_LABEL = "none"


def compile_groups(groups: dict[str, list[str]]) -> dict[str, re.Pattern]:
    return {
        name: re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b")
        for name, words in groups.items()
    }


BODY_RE = compile_groups(BODY_PARTS)
INJURY_RE = compile_groups(INJURY_TYPES)
CAUSE_RE = compile_groups(CAUSES)
LEFT_RE = re.compile(r"\bLEFT\b")
RIGHT_RE = re.compile(r"\bRIGHT\b")
BOTH_RE = re.compile(r"\b(?:BOTH|BILATERAL)\b")


def first_in_text(text: str, patterns: dict[str, re.Pattern]) -> str:
    """Group whose keyword occurs earliest in the text."""
    best, best_pos = NONE_LABEL, len(text) + 1
    for name, pat in patterns.items():
        m = pat.search(text)
        if m and m.start() < best_pos:
            best, best_pos = name, m.start()
    return best


def first_by_priority(text: str, patterns: dict[str, re.Pattern]) -> str:
    """First group (in dictionary order) with any keyword in the text."""
    for name, pat in patterns.items():
        if pat.search(text):
            return name
    return NONE_LABEL


def side_of(text: str) -> str:
    left, right = bool(LEFT_RE.search(text)), bool(RIGHT_RE.search(text))
    if BOTH_RE.search(text) or (left and right):
        return "both"
    return "left" if left else "right" if right else NONE_LABEL


def keyword_features(descriptions: pd.Series) -> pd.DataFrame:
    text = descriptions.fillna("").str.upper().str.split().str.join(" ")
    return pd.DataFrame({
        "body_part": text.map(lambda t: first_in_text(t, BODY_RE)),
        "injury_type": text.map(lambda t: first_by_priority(t, INJURY_RE)),
        "cause": text.map(lambda t: first_in_text(t, CAUSE_RE)),
        "side": text.map(side_of),
        "n_injuries": text.map(lambda t: sum(bool(p.search(t)) for p in BODY_RE.values())),
    }, index=descriptions.index)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    accident = pd.to_datetime(out["DateTimeOfAccident"], utc=True)
    reported = pd.to_datetime(out["DateReported"], utc=True)

    report_year, accident_year = reported.dt.year, accident.dt.year
    missing_years = sorted((set(report_year) | set(accident_year)) - set(CPI_ANNUAL))
    if missing_years:
        raise ValueError(f"No CPI value for year(s): {missing_years}")
    to_2005 = CPI_ANNUAL[BASE_YEAR] / pd.Series(CPI_ANNUAL)
    factor = report_year.map(to_2005)

    out["cpi_factor_2005"] = factor
    out["init_cost_adjusted"] = out["InitialIncurredCalimsCost"] * factor
    if "UltimateIncurredClaimCost" in out.columns:
        out["final_cost_adj"] = out["UltimateIncurredClaimCost"] * factor
        out["net_change_cost"] = out["final_cost_adj"] - out["init_cost_adjusted"]
    # Wages are earned at the time of the accident, so use the accident-year CPI.
    out["weekly_wages_adj"] = out["WeeklyWages"] * accident_year.map(to_2005)
    out["severity"] = out["init_cost_adjusted"] / (out["WeeklyWages"] * factor)
    out["round_number_flag"] = (
        out["InitialIncurredCalimsCost"] % ROUND_MULTIPLE == 0).astype(int)
    out["reporting_delay"] = (reported.dt.normalize() - accident.dt.normalize()).dt.days
    hours, basis = out["HoursWorkedPerWeek"], out["PartTimeFullTime"]
    out["part_time_hours_mismatch_flag"] = (
        ((basis == "P") & (hours >= FULL_TIME_HOURS))
        | ((basis == "F") & (hours < FULL_TIME_HOURS))
    ).astype(int)
    out["total_dependents"] = out["DependentChildren"] + out["DependentsOther"]
    return pd.concat([out, keyword_features(out["ClaimDescription"])], axis=1)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    for name in ("train", "test"):
        df = engineer(pd.read_csv(DATA_DIR / f"{name}.csv"))
        path = OUT_DIR / f"{name}_engineered_v1.csv"
        df.to_csv(path, index=False)
        print(f"Wrote {path} ({len(df):,} rows, {df.shape[1]} columns)")


if __name__ == "__main__":
    main()
