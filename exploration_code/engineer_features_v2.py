"""Feature engineering, version 2.

Copy of engineer_features_v1.py with these changes:
  * Dollar costs are brought to 2005 dollars with the claims-cost trend from
    regression_log_mean_initial_cost.py (slope 0.1127 on the natural-log scale,
    i.e. 11.93% a year), compounded continuously, instead of Australian CPI.
  * Wages are NOT inflation-adjusted, so v1's weekly_wages_adj is dropped.
  * New column hourly_pay.

Reads input_data/train.csv and input_data/test.csv, adds the engineered
columns below, and writes engineered_data/train_engineered_v2.csv and
engineered_data/test_engineered_v2.csv. All original columns are kept.

New columns
-----------
trend_factor_2005        exp(0.1127 * (2005 - year of DateReported)). Multiply a
                         cost stated in report-year dollars by this to get 2005
                         dollars. Below 1 for claims reported in 2006-2007.
init_cost_adjusted       InitialIncurredCalimsCost * trend_factor_2005. The initial
                         estimate is assumed to be made in the year the claim
                         was reported.
final_cost_adj           UltimateIncurredClaimCost * trend_factor_2005, using the
                         same report-year factor (train only; test has no target).
net_change_cost          final_cost_adj - init_cost_adjusted (train only).
severity                 InitialIncurredCalimsCost / WeeklyWages, both unadjusted:
                         weeks of wages the initial estimate represents
                         (identical to v1).
hourly_pay               WeeklyWages / HoursWorkedPerWeek (unadjusted). Set to -1
                         when HoursWorkedPerWeek is 0 or above 168.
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

Run from anywhere:  python exploration_code/engineer_features_v2.py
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
MAX_HOURS = 168  # hours in a week
INVALID_HOURLY_PAY = -1  # hourly_pay when hours are 0 or above MAX_HOURS

# Claims-cost trend: slope of ln(yearly mean initial cost) on years since 1988,
# from regression_log_mean_initial_cost.py (see
# documentation/regression_log_mean_initial_cost.md). Compounded continuously.
TREND_RATE = 0.1127


def trend_factor(year: pd.Series) -> pd.Series:
    """Multiplier from `year` dollars to BASE_YEAR dollars."""
    return np.exp(TREND_RATE * (BASE_YEAR - year))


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

    factor = trend_factor(reported.dt.year)

    out["trend_factor_2005"] = factor
    out["init_cost_adjusted"] = out["InitialIncurredCalimsCost"] * factor
    if "UltimateIncurredClaimCost" in out.columns:
        out["final_cost_adj"] = out["UltimateIncurredClaimCost"] * factor
        out["net_change_cost"] = out["final_cost_adj"] - out["init_cost_adjusted"]
    out["severity"] = out["InitialIncurredCalimsCost"] / out["WeeklyWages"]
    hours = out["HoursWorkedPerWeek"]
    valid_hours = (hours > 0) & (hours <= MAX_HOURS)
    out["hourly_pay"] = (out["WeeklyWages"] / hours.where(valid_hours)).fillna(
        INVALID_HOURLY_PAY)
    out["round_number_flag"] = (
        out["InitialIncurredCalimsCost"] % ROUND_MULTIPLE == 0).astype(int)
    out["reporting_delay"] = (reported.dt.normalize() - accident.dt.normalize()).dt.days
    basis = out["PartTimeFullTime"]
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
        path = OUT_DIR / f"{name}_engineered_v2.csv"
        df.to_csv(path, index=False)
        print(f"Wrote {path} ({len(df):,} rows, {df.shape[1]} columns)")


if __name__ == "__main__":
    main()
