# Renting a flat in Warsaw - how much for what?

Final project, *Introduction to Python and Machine Learning* - **Topic 7** (group 7).

**Authors (first names only):** Mateusz, Piotr, Filip

---

## A. Our question and our hypothesis

> Written before we analysed the data.

**Question:** what makes the rent of a flat in Warsaw higher - size, district, rooms, floor or distance to the metro?

**Hypothesis (what we expect to find):**
1. The size (m²) explains most of the rent - every extra m² costs roughly the same.
2. The price per m² is different between districts: highest in Wola and Mokotów (close to the centre and offices), lowest in Praga-Południe and Ursynów.
3. A flat within 10 minutes' walk of the metro has a higher price per m².

**How we will test it:** ANOVA (price per m² by district), t-test (metro vs no metro), linear regression with dummy variables for the district + one more model, compared with a baseline using the MAE in PLN.

### Who did what

| Member | Main parts |
|---|---|
| [First name 1] | data collection (Mokotów, Wola), `load_data()` cleaning in `tools.py`, presentation part 1-2 |
| [First name 2] | data collection (Praga-Południe), metro check, charts + statistical tests, presentation part 3-4 |
| [First name 3] | data collection (Ursynów), models + "Try it yourself", `keras_part.ipynb`, presentation part 5-6 |

*(Change this table so it says what each of you really did.)*

---

## B. Data

| File | What it is |
|---|---|
| `data/raw_offers.csv` | 120 rental offers copied **by hand** from **otodom.pl** on **11.12.2026**, 30 per district (Mokotów, Wola, Praga-Południe, Ursynów). Columns: `dzielnica` (district), `czynsz_najem` (rent), `oplaty_dodatkowe` (extra costs), `m2`, `pokoje` (rooms), `pietro` (floor), `rok_budowy` (year built), `umeblowane` (furnished), `metro_opis` (what the ad says about the metro), `url`, `data_pobrania` (date). |
| `data/metro_check.csv` | One row per offer: the metro text from the ad, an automatic suggestion (`propozycja_z_opisu`) and our own check `metro_10min` (1 = metro station within a 10-minute walk, 0 = not), filled from the map. |
| `data/offers_clean.csv` | The cleaned data (made by `python tools.py`). |

**How we collected it:** we searched otodom.pl → *Wynajem → Mieszkania → Warszawa → [district]*, sorted by the newest offers, and copied the first 30 real offers per district into a spreadsheet (no web scraper - the website does not allow it). We skipped rooms for rent and duplicate ads of the same flat. *(Check that this sentence matches what you really did.)*

**Minimum from the brief:** 100 offers, 4 districts → we have **120 offers in 4 districts**.

---

## C. Cleaning (`load_data()` in `tools.py`)

- Text → numbers: `"14 000 zł"` → 14000, `"90 m²"` → 90, `"1100 zł/miesiąc"` → 1100.
- **Total monthly cost = rent + extra costs.** Our decision: we always add the extra costs, because the tenant pays them every month.
  `"wliczone"` (included) → 0. Missing (6 offers) → median extra costs per m² in the same district × m².
- **Wrong values:** 2 offers had extra costs exactly equal to the rent (2500/2500, 2700/2700) - this is the deposit typed into the wrong field → treated as missing.
  One offer said floor 10 of 8 → not trusted, filled with the median floor.
- Floor: `"parter"` = 0, `"> 10"` = 11, `"3/4"` → floor 3 of 4.
- Furnished: 6 spellings → 1 / 0; missing → the most common value (1).
- Metro within 10 min: first our map check (`metro_10min`), else our rule on the ad text (`metro_from_description`: ≤ 10 min on foot or ≤ 800 m = 1; further or by bus = 0), else 0 = "not confirmed".
- Price per m² = total cost / m².
- Outliers are **flagged** with the IQR rule on the price per m² (2 luxury flats in Wola), not deleted. The models are trained without them (`model_data()`).

---

## Results (short)

- **ANOVA:** the price per m² is different between districts (p < 0.001). Wola is the most expensive, Ursynów the cheapest per m².
- **t-test:** no difference between flats near the metro and the others (p ≈ 0.6) → hypothesis 3 not supported (see the website, section 6).
- **Models (test MAE, 30 offers):** baseline 1 389 PLN, linear regression 706 PLN, MLP regressor 680 PLN, Keras network 767 PLN.

---

## Files

```
app.py              # the website (Streamlit)
tools.py            # load_data(), cleaning helpers, the train/test split, the models
keras_part.ipynb    # part I: the Keras network (runs on our computer / Colab only)
requirements.txt    # packages for Streamlit Cloud (NOT tensorflow)
README.md
data/               # raw_offers.csv, metro_check.csv, offers_clean.csv
results/            # made by keras_part.ipynb: keras_learning_curve.png, keras_results.json, keras_model.keras
```

## How to run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Keras notebook (part I): `pip install tensorflow`, then open `keras_part.ipynb` and *Run all* (or use Google Colab - see its first cell). It writes the files in `results/`, which the website shows.

## Deploy

share.streamlit.io → Sign in with GitHub → Create app → this repository, branch `main`, file `app.py` → Advanced settings: **Python 3.12** → Deploy. Then open the address in a private window to check it.

## AI tools

We used AI assistants (Claude) to help write code and text. We checked and can explain every line; section 6 of the website says what the AI got wrong.
