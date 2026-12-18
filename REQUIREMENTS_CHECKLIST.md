# Requirements checklist - Group 7, Topic 7 (Renting a flat in Warsaw)

Every requirement from *FINAL_PROJECT_TOPICS* and where it is covered. ✅ = done in the files, 👥 = only the team can do it.

## Section 2 - the 9 parts every project must have

| # | Requirement | Where | Status |
|---|---|---|---|
| A | Question + hypothesis in README.md, written before the analysis | `README.md` → A; website section 1 | ✅ text. 👥 commit README **first**, before the other files (GitHub dates show the order) |
| A | Who did what | `README.md` → "Who did what" | 👥 replace names + real tasks |
| B | ≥ 100 rows (topic minimum), ≥ 4 districts | `data/raw_offers.csv`: 120 offers, 4 districts × 30 | ✅ |
| B | Saved as .csv in `data/` | `data/raw_offers.csv`, `data/metro_check.csv`, `data/offers_clean.csv` | ✅ |
| B | README says where the data comes from and how collected | `README.md` → B | ✅ (👥 check the collection sentence) |
| C | `load_data()` in a separate `tools.py`, reads raw data and cleans it | `tools.py` → `load_data()` | ✅ |
| C | Missing values, types, wrong values, new columns, each step commented | `tools.py` steps 1-10 (text→numbers, missing extra costs, deposit-as-fees, floor 10/8, furnished spellings, metro, total_cost, price_per_m2, outliers) | ✅ |
| D | ≥ 3 charts with titles and axis labels | website section 3: cost vs m², price/m² by district, histogram + rooms bar chart (district selectbox); section 5: budget chart | ✅ (5 charts) |
| D | Descriptive statistics (mean, median, std...) | website section 3: two tables (overall + per district) | ✅ |
| D | One chart changes with a widget | section 3 "Choose a district" selectbox → 2 charts | ✅ |
| E | ≥ 1 test from the course, H₀, p-value, one plain sentence | section 3: ANOVA, Welch t-test, Pearson correlation (+ Kruskal-Wallis check) | ✅ |
| F | ≥ 1 ML model, train/test split, baseline, explainable metric | `tools.make_models()`, `tools.split_data()`; section 4: DummyRegressor, Linear regression, MLP regressor, MAE in PLN | ✅ |
| G | Widget: visitor enters values → prediction | section 5 "Try it yourself" | ✅ |
| H | Limitations of data and model, one surprise, one thing the AI got wrong | section 6 | ✅ draft. 👥 make sure the "AI got wrong" example is your own experience |
| I | `keras_part.ipynb` with Keras network of the topic's type | `keras_part.ipynb`: dense regression network, `Dense(1)` no activation, loss `mse`, metric `mae` | ✅ |
| I | Same train/test split as part F | notebook calls `tools.split_data()` (same function as the app) | ✅ |
| I | Learning curve: training loss dots, validation loss line, one chart | `results/keras_learning_curve.png` | ✅ |
| I | Test score vs best scikit-learn model, which is better and why | notebook section 6-7; website section 4 | ✅ |
| I | Notebook saves chart + scores to `results/`; website shows them, does not train/load the network | `results/keras_results.json`, `results/keras_learning_curve.png`; `app.py` only reads them | ✅ |
| I | Save network as `results/keras_model.keras` | `results/keras_model.keras` | ✅ |
| I | No tensorflow in requirements.txt; notebook runs top to bottom | `requirements.txt`; notebook was executed top to bottom | ✅ |
| - | Privacy: first names only, no faces / identifying info | `AUTHORS` in `app.py` and `README.md` are placeholders for first names; no personal data in the data files | 👥 use first names only |

## Topic 7 - specific steps

| Requirement | Where | Status |
|---|---|---|
| Columns: rent, extra costs, m², rooms, district, floor, year, furnished, metro within 10 min | `data/raw_offers.csv` + `data/metro_check.csv` | ✅ (👥 see metro note below) |
| Clean: total monthly cost = rent + extra costs, decide and explain | `tools.py` step 7; README → C; website section 2 | ✅ |
| Price per m² | `price_per_m2` column | ✅ |
| Chart: rent vs m² | section 3, chart 1 | ✅ |
| Chart: price per m² by district | section 3, chart 2 | ✅ |
| Chart filtered by a selectbox (district) | section 3 "Choose a district" | ✅ |
| ANOVA: price per m² by district | section 3, test 1 | ✅ |
| t-test: metro vs no metro | section 3, test 2 | ✅ |
| Linear regression with district dummies (`pd.get_dummies`) | `tools.make_features()` | ✅ |
| One more model | MLP regressor (scaled, in a pipeline) | ✅ |
| Baseline, MAE in PLN | section 4 table | ✅ |
| Try it: district + m² → expected rent | section 5 | ✅ |
| "Where do I get the most m² for 3 500 PLN?" | section 5 budget slider (default 3 500) + chart | ✅ |
| Keras: dense regression network on total monthly cost, MAE in PLN vs linear regression | notebook + section 4 | ✅ |
| Watch out: luxury flats, median, outliers | IQR outlier flag, mean vs median in charts/tables, models trained without outliers | ✅ |

## Sections 3-5 - website, timeline, presentation

| Requirement | Where | Status |
|---|---|---|
| File layout: app.py, tools.py, keras_part.ipynb, requirements.txt, README.md, data/, results/ | this repository | ✅ |
| requirements.txt: streamlit, pandas, numpy, scikit-learn, scipy, matplotlib, pillow | `requirements.txt` | ✅ |
| Training cached with `@st.cache_resource` | `app.py` → `train_models()` | ✅ |
| Paths exactly `data/`, `results/` (lower case) | all code | ✅ |
| Page sections follow the presentation order 1-6 | `app.py` headers 1-6 | ✅ |
| Public GitHub repo owned by one member, other two as collaborators | - | 👥 |
| ≥ 3 commits from **each** member, spread over time | - | 👥 upload the files in several commits by different members |
| Test locally: `streamlit run app.py` | tested headlessly, no errors | ✅ (👥 run once yourselves) |
| Deploy on share.streamlit.io, Python 3.12, check in a private window | README → Deploy | 👥 |
| Hand in on Blackboard by **20.12, 23:59**: repo link + website link | - | 👥 |
| Wake the app 10 min before class (22.12); plan B: run locally | - | 👥 |
| Every member can explain every line (questions = 20 points) | comments in `tools.py`, `app.py`, notebook | 👥 study the code |

## Open items for the team (before you hand in)

1. **Names:** replace `[First name 1/2/3]` in `app.py` (`AUTHORS`, top of the file) and in `README.md`.
2. **Metro check:** the column `metro_10min` in `data/metro_check.csv` is still empty. Right now the code uses our text rule, and 91 ads that do not mention the metro count as 0. Check each address on a map (walking time to the nearest station ≤ 10 min → 1, else 0) and fill the column; `load_data()` uses it automatically. Then run `keras_part.ipynb` again so `results/` matches.
3. **Website link** in README after deploying.
4. Read section 6 and change the "surprise" / "AI got wrong" text if the numbers change after the metro check.
