"""
app.py - our website (Streamlit)
Final project, Topic 7: Renting a flat in Warsaw - how much for what?

Run locally:   streamlit run app.py
The page follows our presentation: 1. question, 2. data, 3. what the data shows,
4. model (+ Keras), 5. try it yourself, 6. is our result real?
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.metrics import mean_absolute_error

import tools

# ---------------------------------------------------------------------------
# AUTHORS - first names only (the website is public).  <-- CHANGE THESE 3 NAMES
# ---------------------------------------------------------------------------
AUTHORS = ["[First name 1]", "[First name 2]", "[First name 3]"]

st.set_page_config(page_title="Renting a flat in Warsaw", page_icon="🏠", layout="wide")


# ---------------------------------------------------------------------------
# Data and models (cached: computed once, not on every click)
# ---------------------------------------------------------------------------
@st.cache_data
def get_data():
    return tools.load_data()


@st.cache_resource
def train_models():
    """Train all models on the same split (also used by keras_part.ipynb)."""
    df_model = tools.model_data(get_data())
    X_train, X_test, y_train, y_test = tools.split_data(df_model)
    models, scores = {}, {}
    for name, model in tools.make_models().items():
        model.fit(X_train, y_train)
        models[name] = model
        scores[name] = mean_absolute_error(y_test, model.predict(X_test))
    return models, scores, X_train, X_test, y_train, y_test


df = get_data()
report = tools.cleaning_report()
models, scores, X_train, X_test, y_train, y_test = train_models()
lin = models["Linear regression"]


def pln(x):
    """12345.6 -> '12 346' (Polish style: space between thousands)."""
    return f"{x:,.0f}".replace(",", " ")


def one_flat(district, m2, rooms, floor, metro, furnished):
    """One row with the same columns as the training data (dummy variables!)."""
    row = pd.DataFrame([{"district": district, "m2": m2, "rooms": rooms, "floor": floor,
                         "metro_10min": int(metro), "furnished": int(furnished)}])
    return tools.make_features(row)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🏠 Renting a flat in Warsaw - how much for what?")
st.markdown(f"**Authors:** {', '.join(AUTHORS)}")
st.caption("Final project, Introduction to Python and Machine Learning - Topic 7. "
           "Data: our own sample of rental offers from otodom.pl, collected on 11.12.2026.")

# ---------------------------------------------------------------------------
# 1. Our question
# ---------------------------------------------------------------------------
st.header("1. Our question")
st.markdown("""
**Question:** what makes the rent of a flat in Warsaw higher - size, district, rooms, floor or distance to the metro?

**Why it is interesting:** many of us rent or will rent in Warsaw. Offers are hard to compare: some show the rent
with the extra costs (czynsz administracyjny), some without, and every agency says "great location".

**Our hypothesis (written before the analysis):**
1. The size (m²) explains most of the rent - every extra m² costs roughly the same.
2. The price per m² is **different between districts**: highest in Wola and Mokotów (close to the centre and offices),
   lowest in Praga-Południe and Ursynów.
3. A flat within **10 minutes' walk of the metro** has a **higher** price per m².
""")

# ---------------------------------------------------------------------------
# 2. Our data
# ---------------------------------------------------------------------------
st.header("2. Our data")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Offers", len(df))
c2.metric("Districts", df["district"].nunique())
c3.metric("Median total cost", f"{pln(df['total_cost'].median())} PLN")
c4.metric("Median price per m²", f"{df['price_per_m2'].median():.0f} PLN")

st.markdown(f"""
**Where it comes from:** we copied **{report['rows']} rental offers** by hand from **otodom.pl** on 11 December 2026,
30 offers in each of **4 districts** (Mokotów, Wola, Praga-Południe, Ursynów). For every offer we wrote down the rent, the
extra costs, m², rooms, floor, year of the building, furnished, what the ad says about the metro, and the link.
We did **not** use a web scraper. In a second file (`metro_check.csv`) we check if the metro is within a 10-minute walk.

**What we had to clean** (all in `load_data()` in `tools.py`):
- every number was text: `"14 000 zł"`, `"90 m²"`, `"1100 zł/miesiąc"` → numbers;
- **total monthly cost = rent + extra costs.** In {report['extra_included']} offers the extra costs are "wliczone" (included) → 0;
  in {report['extra_missing']} offers they are missing → we filled them with the median extra costs per m² in the same district × m²;
- **problem 1:** in {report['extra_equals_rent']} offers the "extra costs" were **exactly the same as the rent** (2 500 / 2 500 and 2 700 / 2 700) -
  that is the deposit (kaucja) typed into the wrong field, not a monthly cost, so we treated it as missing;
- **problem 2:** the floor was written in many ways: `"2/6"`, `"parter/9"`, `"> 10/15"`, `"5"`, and one offer said floor **10 of 8** - impossible, so we did not trust it;
- "furnished" had {report['furnished_spellings']} different spellings ("meble", "W pełni umeblowane", "bez mebli", ...) and {report['furnished_missing']} empty values → 1/0;
- the metro: {report['metro_text_missing']} ads say nothing about the metro, many others only "metro nearby". Our rule:
  1 = our map check, or the ad clearly says ≤ 10 min on foot / ≤ 800 m; 0 = further, by bus, or not confirmed;
- the year of the building is missing in {report['year_missing']} offers - we use it only in a chart, not in the model;
- outliers: we **flag** them with the IQR rule on the price per m² (not deleted from the data).
""")
with st.expander("Show the clean data"):
    st.dataframe(df.drop(columns=["extra_costs_filled", "extra_costs_wrong"]), width="stretch")
    st.caption("metro_source tells where the metro value comes from: map check, ad text or not stated.")

# ---------------------------------------------------------------------------
# 3. What the data shows
# ---------------------------------------------------------------------------
st.header("3. What the data shows")

st.subheader("Descriptive statistics")
desc = df[["total_cost", "rent", "extra_costs", "m2", "price_per_m2"]].agg(["mean", "median", "std", "min", "max"]).round(1)
st.dataframe(desc, width="stretch")
by_district = df.groupby("district").agg(
    offers=("id", "count"), median_total_cost=("total_cost", "median"),
    mean_price_per_m2=("price_per_m2", "mean"), median_price_per_m2=("price_per_m2", "median"),
    std_price_per_m2=("price_per_m2", "std"), median_m2=("m2", "median"),
    metro_10min_share=("metro_10min", "mean")).round(1)
st.dataframe(by_district, width="stretch")

colors = {"Mokotów": "#1f77b4", "Praga-Południe": "#ff7f0e", "Ursynów": "#2ca02c", "Wola": "#d62728"}
left, right = st.columns(2)

with left:  # Chart 1: total cost vs m²
    fig, ax = plt.subplots(figsize=(6, 4))
    for d in tools.DISTRICTS:
        part = df[df["district"] == d]
        ax.scatter(part["m2"], part["total_cost"], label=d, alpha=0.75, color=colors[d])
    out = df[df["outlier"]]
    ax.scatter(out["m2"], out["total_cost"], facecolors="none", edgecolors="black", s=120, label="outlier")
    ax.set_title("Total monthly cost vs size of the flat")
    ax.set_xlabel("size (m²)")
    ax.set_ylabel("total monthly cost (PLN)")
    ax.legend(fontsize=8)
    st.pyplot(fig)

with right:  # Chart 2: price per m² by district
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([df.loc[df["district"] == d, "price_per_m2"] for d in tools.DISTRICTS])
    ax.set_xticks(range(1, len(tools.DISTRICTS) + 1), tools.DISTRICTS)
    ax.set_title("Price per m² by district")
    ax.set_xlabel("district")
    ax.set_ylabel("total cost per m² (PLN)")
    st.pyplot(fig)

# Chart 3: filtered by a selectbox (district)
st.subheader("Choose a district")
choice = st.selectbox("District", tools.DISTRICTS, index=3)
part = df[df["district"] == choice]
left, right = st.columns(2)
with left:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(part["total_cost"], bins=12, color=colors[choice], edgecolor="white")
    ax.axvline(part["total_cost"].median(), color="black", linestyle="--", label="median")
    ax.axvline(part["total_cost"].mean(), color="grey", linestyle=":", label="mean")
    ax.set_title(f"Total monthly cost in {choice}")
    ax.set_xlabel("total monthly cost (PLN)")
    ax.set_ylabel("number of offers")
    ax.legend()
    st.pyplot(fig)
with right:
    fig, ax = plt.subplots(figsize=(6, 4))
    means = part.groupby("rooms")["total_cost"].median()
    ax.bar(means.index.astype(str), means.values, color=colors[choice])
    ax.set_title(f"Median total cost by number of rooms in {choice}")
    ax.set_xlabel("rooms")
    ax.set_ylabel("median total monthly cost (PLN)")
    st.pyplot(fig)
st.caption(f"{choice}: {len(part)} offers, mean {pln(part['total_cost'].mean())} PLN, "
           f"median {pln(part['total_cost'].median())} PLN. When the mean is much higher than the median, "
           "a few expensive flats pull it up.")

# Statistical tests
st.subheader("Statistical tests")
groups = [df.loc[df["district"] == d, "price_per_m2"] for d in tools.DISTRICTS]
anova = stats.f_oneway(*groups)
kruskal = stats.kruskal(*groups)
near = df.loc[df["metro_10min"] == 1, "price_per_m2"]
far = df.loc[df["metro_10min"] == 0, "price_per_m2"]
ttest = stats.ttest_ind(near, far, equal_var=False)   # Welch t-test: the groups have different sizes and spread
r, r_p = stats.pearsonr(df["m2"], df["total_cost"])

st.markdown(f"""
**Test 1 - ANOVA: is the price per m² different in different districts?**
- H₀: the mean price per m² is the same in all 4 districts.
- F = {anova.statistic:.2f}, **p-value = {anova.pvalue:.1e}**
- **In plain words:** {"the p-value is far below 0.05, so we reject H₀ - where the flat is really changes the price per m² (it is not chance)." if anova.pvalue < 0.05 else "the p-value is above 0.05, so we cannot say the districts differ."}
  Because of the outliers we also checked the Kruskal-Wallis test (it uses ranks, not means): p = {kruskal.pvalue:.1e} - the same answer.

**Test 2 - t-test: metro within 10 minutes vs no metro**
- H₀: the mean price per m² is the same for flats near the metro and the other flats.
- {len(near)} flats near the metro (mean {near.mean():.0f} PLN/m²) vs {len(far)} others (mean {far.mean():.0f} PLN/m²);
  Welch t = {ttest.statistic:.2f}, **p-value = {ttest.pvalue:.2f}**
- **In plain words:** {"p < 0.05, so the metro really changes the price per m²." if ttest.pvalue < 0.05 else "p is much higher than 0.05, so in our data we cannot see that a flat near the metro costs more per m² - our hypothesis 3 is not supported."}

**Test 3 - correlation of size and total cost:** r = {r:.2f}, p = {r_p:.1e}. Bigger flats cost more - a strong, real relationship.
""")

# ---------------------------------------------------------------------------
# 4. Our model
# ---------------------------------------------------------------------------
st.header("4. Our model")
st.markdown(f"""
**What we predict:** the total monthly cost (PLN) from m², rooms, floor, metro within 10 min, furnished and the district.
The district is a word, so we turn it into **dummy variables** with `pd.get_dummies` (Mokotów = the reference district).

**Split:** {len(X_train)} offers for training, {len(X_test)} for the test (`test_size=0.25`, `random_state=42`,
stratified by district so every district is in the test). The {int(df['outlier'].sum())} flagged outliers are not used for the models: with only
~120 offers one luxury flat in the test set changes the error a lot.

**Baseline:** a `DummyRegressor` that always says the mean total cost. A model is only useful if it beats this.
**Metric: MAE** = the average error in PLN ("on average our prediction is X PLN off").
""")
score_table = pd.DataFrame({"Model": list(scores), "Test MAE (PLN)": [round(s) for s in scores.values()]})
st.dataframe(score_table, hide_index=True, width="content")
best = min((n for n in scores if not n.startswith("Baseline")), key=scores.get)
st.markdown(f"""
The best scikit-learn model is the **{best}** (MAE {scores[best]:.0f} PLN), about
**{scores['Baseline (mean)'] - scores[best]:.0f} PLN better than the baseline**. For a flat that costs ~{pln(df['total_cost'].median())} PLN
a month that is an error of about {scores[best] / df['total_cost'].median():.0%} - good for a first idea of a fair price, not for an exact one.
The MLP is only slightly better than the linear regression, so we use the **linear regression to explain** the prices:
""")
coef = pd.DataFrame({"feature": X_train.columns, "PLN per unit": lin.coef_.round(0)})
coef["meaning"] = [
    "each extra m²", "each extra room (same m²)", "each floor higher", "metro within 10 min (vs not)",
    "furnished (vs not)", "Praga-Południe instead of Mokotów", "Ursynów instead of Mokotów", "Wola instead of Mokotów"]
st.dataframe(coef, hide_index=True, width="stretch")

# Keras results (made by keras_part.ipynb - the website does not train or load the network)
st.subheader("Our Keras network (part I)")
res_file, curve_file = Path(__file__).parent / "results/keras_results.json", Path(__file__).parent / "results/keras_learning_curve.png"
if res_file.exists() and curve_file.exists():
    res = json.loads(res_file.read_text())
    left, right = st.columns([3, 2])
    with left:
        st.image(str(curve_file), caption="Training loss (dots) and validation loss (line)")
    with right:
        st.markdown(f"""
**Network:** {res['network']}, {res['epochs']} epochs, the same train/test split as above.

| Model | Test MAE (PLN) |
|---|---|
| Keras network | **{res['keras_test_mae']:.0f}** |
| Linear regression | {res['linear_regression_test_mae']:.0f} |
| MLP regressor | {res['mlp_test_mae']:.0f} |
| Baseline (mean) | {res['baseline_test_mae']:.0f} |

**Did it win?** {"Yes" if res['keras_better'] else "No"} - the best scikit-learn model ({res['best_sklearn_model']}) has MAE
{res['best_sklearn_test_mae']:.0f} PLN.
""")
    st.markdown(f"""
**Why?** The validation loss is lowest at epoch {res['best_val_epoch']} and then slowly goes **up** while the training loss keeps going down -
the network starts to learn the ~70 training offers by heart (overfitting). With so little data a simple linear model
with 9 numbers is as good or better, and we can explain each of its numbers. More offers, Dropout or fewer epochs would help the network.
""")
else:
    st.info("Run keras_part.ipynb to create results/keras_results.json and results/keras_learning_curve.png.")

# ---------------------------------------------------------------------------
# 5. Try it yourself
# ---------------------------------------------------------------------------
st.header("5. Try it yourself")
st.markdown("Describe a flat and our model estimates the fair **total monthly cost** (rent + extra costs).")
c1, c2, c3 = st.columns(3)
with c1:
    t_district = st.selectbox("District ", tools.DISTRICTS, key="t_district")
    t_m2 = st.slider("Size (m²)", 20, 120, 50)
with c2:
    t_rooms = st.slider("Rooms", 1, 4, 2)
    t_floor = st.slider("Floor (0 = ground floor)", 0, 11, 3)
with c3:
    t_metro = st.checkbox("Metro within a 10 min walk")
    t_furnished = st.checkbox("Furnished", value=True)
    t_model = st.radio("Model", ["Linear regression", "MLP regressor"], horizontal=True)

flat = one_flat(t_district, t_m2, t_rooms, t_floor, t_metro, t_furnished)
pred = float(models[t_model].predict(flat)[0])
st.success(f"**Expected total monthly cost: {pln(pred)} PLN** (± about {pln(scores[t_model])} PLN, our average error) "
           f"= {pred / t_m2:.0f} PLN per m²")

offer = st.number_input("Have an offer? Enter its total monthly cost (PLN) to compare", min_value=0, value=0, step=100)
if offer > 0:
    diff = (offer - pred) / pred
    verdict = "more expensive than" if diff > 0 else "cheaper than"
    st.write(f"This offer is **{abs(diff):.0%} {verdict}** what our model expects.")

st.subheader("Where do I get the most m² for my budget?")
budget = st.slider("My budget for the total monthly cost (PLN)", 2500, 8000, 3500, step=100)
sizes = np.arange(15, 161)
rows = []
for d in tools.DISTRICTS:
    X = pd.concat([one_flat(d, s, t_rooms, t_floor, t_metro, t_furnished) for s in sizes], ignore_index=True)
    affordable = sizes[lin.predict(X) <= budget]
    rows.append({"district": d, "max m² for the budget": int(affordable.max()) if len(affordable) else 0})
budget_table = pd.DataFrame(rows).sort_values("max m² for the budget", ascending=False)
fig, ax = plt.subplots(figsize=(7, 3))
ax.barh(budget_table["district"], budget_table["max m² for the budget"],
        color=[colors[d] for d in budget_table["district"]])
ax.set_title(f"The biggest flat you can expect for {budget} PLN a month")
ax.set_xlabel("size (m²) - linear regression")
ax.set_ylabel("district")
ax.invert_yaxis()
st.pyplot(fig)
top = budget_table.iloc[0]
st.markdown(f"For **{budget} PLN** you get the most space in **{top['district']}** - about **{top['max m² for the budget']} m²** "
            f"(with {t_rooms} room(s), floor {t_floor}, {'near' if t_metro else 'not near'} the metro, "
            f"{'furnished' if t_furnished else 'not furnished'} - change them above).")

# ---------------------------------------------------------------------------
# 6. Is our result real?
# ---------------------------------------------------------------------------
st.header("6. Is our result real?")
metro_coef = float(coef.loc[coef["feature"] == "metro_10min", "PLN per unit"].iloc[0])
ursynow = df[df["district"] == "Ursynów"].groupby("metro_10min")["price_per_m2"].mean()
st.markdown(f"""
**Limitations of our data**
- Only {len(df)} offers, 4 of 18 districts, all copied on **one day** in December - we cannot say anything about Białołęka, Śródmieście or the summer.
- These are **asking prices**, not the rent people really pay after negotiating.
- Our metro column is partly a **rule on the ad text**: {int((df['metro_source'] == 'not stated').sum())} ads say nothing clear, so for them "0" means
  "not confirmed", not "far". Some flats near the metro are surely counted as 0.
- Missing extra costs were filled with a district median, and {int(df['outlier'].sum())} luxury flats were left out of the models.

**Limitations of our model**
- Average error ~{scores[best]:.0f} PLN; it is worst for big and luxury flats (few examples).
- It does not know the standard of the flat (new kitchen? balcony? view?) - this is in the photos, not in our columns.

**What surprised us**
- The metro does **not** make flats more expensive in our data (t-test p = {ttest.pvalue:.2f}; the model even gives {metro_coef:+.0f} PLN).
  The reason is Ursynów: the flats next to Kabaty, Natolin and Stokłosy stations cost **{ursynow.get(1, float('nan')):.0f} PLN/m²**,
  the other Ursynów flats {ursynow.get(0, float('nan')):.0f} PLN/m². The metro there is at the edge of the city, far from the centre.
  Being close to the **centre** (Wola) matters more than being close to *a* metro station.
- Praga-Południe is not much cheaper per m² than Mokotów - the cheapest per m² is Ursynów (bigger flats, further out).

**What the AI got wrong (and how we noticed)**
- We asked an AI to sort the metro descriptions into yes / no / unclear. It marked *"Stacja metra Płocka znajduje się zaledwie około 150 metrów
  od budynku"* (150 m from the station!) and *"Kilka minut pieszo do stacji metra Rondo Daszyńskiego"* as **unclear**. We noticed when we read
  the Wola offers one by one, and we wrote our own rule (`metro_from_description` in `tools.py`) that reads metres and minutes.

**With more time** we would check every address on the map (walking time to the nearest station), collect 300+ offers in all districts and add
the standard of the flat.
""")

st.divider()
st.caption(f"Made by {', '.join(AUTHORS)} · Code and data on GitHub · Built with Python, pandas, scikit-learn, SciPy, matplotlib and Streamlit.")
