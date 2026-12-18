"""
tools.py - cleaning and helper functions for our project
"Renting a flat in Warsaw - how much for what?" (Topic 7)

app.py (the website) and keras_part.ipynb (the Keras network) both import
from this file, so the cleaning and the train/test split are exactly the same
in both places.
"""

import re

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Settings used everywhere (one place = easy to change in the questions part)
# ---------------------------------------------------------------------------
import os
HERE = os.path.dirname(os.path.abspath(__file__))  # folder of this file, so paths work from anywhere
RAW_OFFERS = os.path.join(HERE, "data", "raw_offers.csv")     # the offers we copied by hand from otodom.pl
METRO_CHECK = os.path.join(HERE, "data", "metro_check.csv")   # our metro check (one row per offer)
CLEAN_FILE = os.path.join(HERE, "data", "offers_clean.csv")   # the cleaned data (written by save_clean_data)

TARGET = "total_cost"                  # what we predict: rent + extra costs, PLN / month
NUMERIC_FEATURES = ["m2", "rooms", "floor", "metro_10min", "furnished"]
DISTRICTS = ["Mokotów", "Praga-Południe", "Ursynów", "Wola"]
TEST_SIZE = 0.25                       # 25 % of the offers are kept for the test
RANDOM_STATE = 42                      # the same split every time we run the code

MAX_WALK_MIN = 10                      # "metro within 10 min walk"
MAX_WALK_M = 800                       # ~10 min walk at ~80 m per minute


# ---------------------------------------------------------------------------
# Small parsing helpers (each one turns one messy text column into numbers)
# ---------------------------------------------------------------------------
def to_number(text):
    """'14 000 zł' -> 14000.0, '28.5 m²' -> 28.5, '' / NaN -> NaN."""
    if pd.isna(text):
        return np.nan
    text = str(text).replace("\xa0", " ").replace(",", ".")
    text = text.replace(" ", "")                      # '14 000' -> '14000'
    match = re.search(r"\d+(\.\d+)?", text)          # the first number in the text
    return float(match.group()) if match else np.nan


def parse_extra_costs(text):
    """Extra costs (czynsz administracyjny) per month.
    'wliczone' (= included in the rent) -> 0, empty -> NaN (we fill it later)."""
    if pd.isna(text):
        return np.nan
    if "wliczon" in str(text).lower():
        return 0.0
    return to_number(text)


def parse_floor(text):
    """'2/6' -> (2, 6), 'parter/9' -> (0, 9), '> 10/15' -> (11, 15), '5' -> (5, NaN)."""
    if pd.isna(text):
        return np.nan, np.nan
    text = str(text).strip().lower()
    parts = text.split("/")
    floor_txt = parts[0].strip()
    total = to_number(parts[1]) if len(parts) > 1 else np.nan
    if floor_txt.startswith("parter"):          # ground floor
        floor = 0.0
    elif floor_txt.startswith(">"):             # the website writes '> 10' for 11+
        floor = to_number(floor_txt) + 1
    else:
        floor = to_number(floor_txt)
    return floor, total


def parse_furnished(text):
    """1 = furnished, 0 = not furnished, NaN = not written in the offer."""
    if pd.isna(text):
        return np.nan
    text = str(text).lower()
    if "nie" in text or "bez" in text:          # 'nieumeblowane', 'bez mebli', 'nie jest ...'
        return 0.0
    return 1.0                                   # 'meble', 'w pełni umeblowane', ...


def metro_from_description(text):
    """Our rule for 'metro within a 10 min walk' when we only have the ad text.
    1 = the ad clearly says <= 10 min on foot or <= 800 m, or 'right next to the station'
    0 = the ad says it is further, or you need a bus / tram to get to the metro
    NaN = the ad does not say (or is too vague, e.g. 'metro nearby')."""
    if pd.isna(text):
        return np.nan
    t = str(text).lower()

    # 1) a distance in metres or kilometres, e.g. '150 m', '600m', '1,45 km'
    km = re.search(r"(\d+[.,]?\d*)\s*km", t)
    if km:
        return 1.0 if float(km.group(1).replace(",", ".")) * 1000 <= MAX_WALK_M else 0.0
    metres = re.search(r"(\d+)\s*(m\b|m\.|metr)", t)
    if metres:
        return 1.0 if float(metres.group(1)) <= MAX_WALK_M else 0.0

    # 2) you need a bus or tram -> not a walk to the metro
    if ("autobus" in t or "dojazd" in t) and "min" in t:
        return 0.0

    # 3) a time in minutes, e.g. '7 minut', '1–2 minuty', '2-3 minuty pieszo'
    minutes = re.findall(r"(\d+)\s*(?:-|–)?\s*(\d+)?\s*min", t)
    if minutes:
        low, high = minutes[0]
        walk = float(high or low)               # the worse case of '2-3 min'
        return 1.0 if walk <= MAX_WALK_MIN else 0.0

    # 4) words that mean 'at the station'
    if any(w in t for w in ["przy samym wejściu", "bezpośrednio przy", "tuż przy",
                            "nad stacją", "przy metrze", "kilka minut pieszo",
                            "kilka minut spacerem"]):
        return 1.0
    return np.nan                                # vague -> we do not guess


# ---------------------------------------------------------------------------
# C. load_data(): read the raw data and clean it
# ---------------------------------------------------------------------------
def load_data(offers_path=RAW_OFFERS, metro_path=METRO_CHECK):
    """Read the raw offers + our metro check and return one clean DataFrame."""
    raw = pd.read_csv(offers_path, dtype=str)            # read everything as text first
    metro = pd.read_csv(metro_path, dtype=str)

    df = pd.DataFrame()
    df["id"] = raw["id"]
    df["district"] = raw["dzielnica"].str.strip()

    # 1) Text -> numbers: '7500 zł' -> 7500, '90 m²' -> 90
    df["rent"] = raw["czynsz_najem"].apply(to_number)
    df["extra_costs"] = raw["oplaty_dodatkowe"].apply(parse_extra_costs)
    df["m2"] = raw["m2"].apply(to_number)
    df["rooms"] = raw["pokoje"].apply(to_number)
    df["year_built"] = raw["rok_budowy"].apply(to_number)

    # 2) Floor: '3/4' -> floor 3 of 4; ground floor ('parter') = 0
    floors = raw["pietro"].apply(parse_floor)
    df["floor"] = [f for f, _ in floors]
    df["floors_total"] = [t for _, t in floors]
    # wrong value: a flat cannot be above the top floor (e.g. '10/8') -> we do not trust it
    wrong_floor = df["floor"] > df["floors_total"]
    df.loc[wrong_floor, ["floor", "floors_total"]] = np.nan
    df["floor"] = df["floor"].fillna(df["floor"].median())   # missing floor -> the median floor

    # 3) Furnished: 1 / 0; when the offer does not say, we use the most common value (1)
    df["furnished"] = raw["umeblowane"].apply(parse_furnished)
    df["furnished"] = df["furnished"].fillna(df["furnished"].mode()[0])

    # 4) Metro within a 10 min walk.
    #    First choice: our own check on the map (column metro_10min in metro_check.csv).
    #    If that is empty: our rule on the text of the ad (metro_from_description).
    #    If the ad says nothing clear: 0 = "not confirmed to be within 10 min".
    metro = metro.set_index("id").reindex(df["id"])
    manual = pd.to_numeric(metro["metro_10min"], errors="coerce").to_numpy()
    from_text = raw["metro_opis"].apply(metro_from_description).to_numpy()
    df["metro_source"] = np.where(~np.isnan(manual), "map check",
                                  np.where(~np.isnan(from_text), "ad text", "not stated"))
    df["metro_10min"] = np.where(~np.isnan(manual), manual,
                                 np.where(~np.isnan(from_text), from_text, 0.0))

    # 5) Wrong value: in 2 offers the 'extra costs' are exactly the same as the rent
    #    (2700/2700, 2500/2500). This is almost surely the deposit (kaucja) copied into
    #    the wrong field, not a monthly cost -> we treat it as missing.
    df["extra_costs_wrong"] = df["extra_costs"] == df["rent"]
    df.loc[df["extra_costs_wrong"], "extra_costs"] = np.nan

    # 6) Missing extra costs: we fill them with the median 'extra costs per m²' of the
    #    same district x the size of the flat (a 90 m² flat pays more than a 30 m² one).
    df["extra_costs_filled"] = df["extra_costs"].isna()
    per_m2 = (df["extra_costs"] / df["m2"]).groupby(df["district"]).transform("median")
    df["extra_costs"] = df["extra_costs"].fillna((per_m2 * df["m2"]).round(-1))

    # 7) New columns: total monthly cost and the price per m²
    df["total_cost"] = df["rent"] + df["extra_costs"]
    df["price_per_m2"] = (df["total_cost"] / df["m2"]).round(1)

    # 8) Year of building: 35 offers do not say. We keep NaN here (no fake years in the
    #    charts) and only use it for a chart, not in the model.
    df["new_building"] = (df["year_built"] >= 2010).astype(float)
    df.loc[df["year_built"].isna(), "new_building"] = np.nan

    # 9) Remove duplicates (the same offer copied twice) and impossible rows
    df = df.drop_duplicates(subset="id")
    df = df[(df["m2"] > 10) & (df["rent"] > 500)]

    # 10) Flag outliers (not deleted!): IQR rule on the price per m²
    q1, q3 = df["price_per_m2"].quantile([0.25, 0.75])
    df["outlier"] = (df["price_per_m2"] > q3 + 1.5 * (q3 - q1)) | (df["price_per_m2"] < q1 - 1.5 * (q3 - q1))

    # nice types
    for col in ["rooms", "floor", "metro_10min", "furnished"]:
        df[col] = df[col].astype(int)
    return df.reset_index(drop=True)


def cleaning_report(offers_path=RAW_OFFERS):
    """Numbers we show on the website in 'Our data' (what we had to clean)."""
    raw = pd.read_csv(offers_path, dtype=str)
    floors = raw["pietro"].apply(parse_floor)
    return {
        "rows": len(raw),
        "extra_missing": int(raw["oplaty_dodatkowe"].isna().sum()),
        "extra_included": int(raw["oplaty_dodatkowe"].str.contains("wliczon", na=False).sum()),
        "year_missing": int(raw["rok_budowy"].isna().sum()),
        "furnished_missing": int(raw["umeblowane"].isna().sum()),
        "furnished_spellings": int(raw["umeblowane"].nunique()),
        "floor_wrong": int(sum(1 for f, t in floors if not np.isnan(t) and f > t)),
        "extra_equals_rent": int((raw["czynsz_najem"].apply(to_number)
                                  == raw["oplaty_dodatkowe"].apply(parse_extra_costs)).sum()),
        "metro_text_missing": int(raw["metro_opis"].isna().sum()),
    }


# ---------------------------------------------------------------------------
# Features + the one train/test split used by the website AND the Keras notebook
# ---------------------------------------------------------------------------
def make_features(df):
    """X with dummy variables for the district (pd.get_dummies, as in class).
    drop_first=True: Mokotów is the reference district (all district dummies = 0)."""
    X = df[NUMERIC_FEATURES].copy()
    district = pd.Categorical(df["district"], categories=DISTRICTS)
    dummies = pd.get_dummies(district, prefix="district", drop_first=True, dtype=int)
    dummies.index = X.index
    return pd.concat([X, dummies], axis=1)


def model_data(df):
    """The offers we use for the models: without the outliers flagged in load_data().
    Two luxury flats in Wola (~60 m² for > 16 000 PLN) are far from all the others;
    with ~120 offers one such flat in the test set changes the MAE by ~100 PLN.
    They stay in the charts and in the tests - only the models skip them."""
    return df[~df["outlier"]].reset_index(drop=True)


def split_data(df):
    """The same split every time: 75 % train, 25 % test, stratified by district
    so that every district is in the test set."""
    X = make_features(df)
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
                            stratify=df["district"])


def make_models():
    """The models we compare (part F). All of them get exactly the same X and y.
    - baseline: always predicts the mean total cost of the training offers
    - linear regression: easy to explain (each coefficient = PLN per unit)
    - MLP: a small neural network from scikit-learn; it needs scaled inputs, so we put
      StandardScaler in a pipeline (the scaler learns mean/std from the training set only).
      8 neurons and a strong alpha (regularisation) because we only have ~90 training rows."""
    return {
        "Baseline (mean)": DummyRegressor(strategy="mean"),
        "Linear regression": LinearRegression(),
        "MLP regressor": make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(8,), alpha=10, learning_rate_init=0.01,
                         max_iter=20000, random_state=RANDOM_STATE)),
    }


def save_clean_data(path=CLEAN_FILE):
    """Write the clean data to data/ (run: python tools.py)."""
    df = load_data()
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    clean = save_clean_data()
    print(clean.head())
    print(clean.shape)
    print(clean["metro_source"].value_counts())
