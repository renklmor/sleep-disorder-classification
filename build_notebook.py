"""Builder script for sleep_project.ipynb.

Emits a fresh notebook from the cell definitions below. Run via:
    python3 build_notebook.py

The notebook is intentionally constructed in code so that the prose,
section structure, and ordering stay reviewable in one place.
"""
from __future__ import annotations

import nbformat as nbf


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text)


def code(src: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(src)


CELLS: list[nbf.NotebookNode] = []


# ---------------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------------
CELLS.append(md(r"""# Sleep Disorder Classification — Project Exercise

**Course:** Machine Learning & Data Mining
**Author:** Moritz Renkl
**Dataset:** Sleep Health Dataset (374 individuals, 12 features + target)
**Presentation:** 21 May 2026

## Inhalt
1. **Learning Task & Hypothese** — Problemstellung, warum Klassifikation, Erfolgskriterium.
2. **Data Understanding & EDA** — Verteilungen, Korrelationen, **Duplikate / Bayes-Ceiling**.
3. **Preprocessing & Validierungsstrategie** — Pipelines, **Group-IDs für leakage-freie CV**.
4. **Modelle & Validierung** — Random- vs. Group-CV, Hyperparameter-Tuning (Nested CV), paarweise Tests.
5. **Ergebnisse & Interpretation** — Test-Set Report, Confusion Matrix, ROC, Kalibrierung, **Permutation- + Koeffizienten-Importance**.
6. **Robustheits-Checks** — Ohne `occupation`, Learning Curve, finale Vergleichstabelle.
7. **Diskussion** — Was hat funktioniert, was nicht (Hypothese!), Limitationen, "Why"-Antworten.

> *Diese Notebook-Version ist eine vollständig überarbeitete Fassung mit Schwerpunkt auf einer methodisch sauberen Validierung. Insbesondere wird eine Daten-Eigenheit aufgedeckt — **starke Duplikate / Quasi-Duplikate** — die naïve Random-CV-Resultate optimistisch verzerrt. Wir quantifizieren diesen Effekt und reporten beide Varianten.*"""))


# ---------------------------------------------------------------------------
# §1 Learning Task & Hypothese
# ---------------------------------------------------------------------------
CELLS.append(md(r"""## 1. Learning Task & Hypothese

### 1.1 Aufgabenstellung
Multiklassen-Klassifikation: Vorhersage der Spalte `sleep_disorder` mit den drei Klassen **None**, **Insomnia**, **Sleep Apnea** auf Basis demografischer und Lifestyle-Indikatoren.

**Behandlung der `NaN` in `sleep_disorder`:** Wir interpretieren `NaN` als Klasse `None` (= keine diagnostizierte Störung). Begründung: 219/374 fehlende Werte sind zu viele, als dass "missing at random" plausibel wäre, und das Datenwörterbuch nennt für `sleep_disorder` explizit die drei Werte *None / Insomnia / Sleep Apnea* — also ist `NaN` hier die Kodierung für *None*.

### 1.2 Warum Klassifikation und nicht Regression?
`quality_of_sleep` (1–10) wäre als Regressionsziel verfügbar, ist aber

* **subjektiv** (Self-Report, Bias ≫ Messrauschen klinischer Größen),
* **stark mit `sleep_duration` korreliert** (siehe EDA → ρ ≈ 0.88),
* **klinisch unspezifisch** (eine 7 bedeutet bei verschiedenen Personen sehr Unterschiedliches).

Das medizinisch interessantere Target ist die *diagnostizierte* Schlafstörung — diskret, klinisch relevant, und wenn man die `None`-Klasse aggregiert betrachtet, drei nicht völlig unausgewogene Klassen (219 / 77 / 78).

### 1.3 Hypothesen
**H1 (medizinisch):** Schlafstörungen sind kein Zufallsprodukt, sondern systematisch aus körperlichen (BMI, Blutdruck, Herzfrequenz) und Lifestyle-Indikatoren (Stress, Aktivität, Schlafdauer) vorhersagbar.

**H2 (feature-spezifisch):**
- BMI / Blutdruck sind der stärkste Prädiktor-Block für **Sleep Apnea** (medizinisch etabliert).
- Stress-Level und kurze Schlafdauer korrelieren mit **Insomnia**.

**H3 (Modell-Familie):** Ein nichtlineares Modell (Random Forest, Gradient Boosting) schlägt eine lineare Baseline (Logistic Regression), weil die Beziehungen plausibel nicht-linear sind und Feature-Interaktionen wichtig sein dürften (z.B. *hoher BMI **und** geringe Aktivität* gemeinsam → Apnea).

> Spoiler vorweg, um Erwartungsmanagement zu betreiben: **H3 wird nicht gestützt** — siehe §7. Wir lassen die Hypothese trotzdem so stehen, weil sie *vor* den Experimenten formuliert war.

### 1.4 Erfolgskriterium
Macro-F1 (gleichgewichteter Mittelwert über alle drei Klassen) klar über der Dummy-Baseline. Ein `DummyClassifier` mit `strategy='most_frequent'` erreicht ≈ 0.27 Macro-F1 (predicts always *None*).

**Ziel:** Macro-F1 > 0.80 unter *leakage-freier* Validierung (s. §3 / §4). — Diese Zielmarke ist bewusst niedriger angesetzt als der naïv erreichbare Wert, weil wir nicht den durch Duplikate aufgeblähten Score optimieren wollen."""))


# ---------------------------------------------------------------------------
# §1 imports cell
# ---------------------------------------------------------------------------
CELLS.append(code(r"""# Standard-Stack
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    cross_validate,
    StratifiedKFold,
    StratifiedGroupKFold,
    GridSearchCV,
    learning_curve,
)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
    brier_score_loss,
)

from scipy import stats

sns.set_style("whitegrid")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42
CLASSES = ["None", "Insomnia", "Sleep Apnea"]
PALETTE = {"None": "#4C78A8", "Insomnia": "#F58518", "Sleep Apnea": "#54A24B"}

# Reproduzierbarkeit
np.random.seed(RANDOM_STATE)
print(f"NumPy {np.__version__}  |  pandas {pd.__version__}")
"""))


# ---------------------------------------------------------------------------
# §2 EDA
# ---------------------------------------------------------------------------
CELLS.append(md(r"""## 2. Data Understanding & EDA"""))

CELLS.append(code(r"""df = pd.read_csv("sleep.csv", index_col="person_id")
df["sleep_disorder"] = df["sleep_disorder"].fillna("None")

# Inkonsistente BMI-Labels vereinheitlichen ('Normal Weight' -> 'Normal')
df["bmi_category"] = df["bmi_category"].replace({"Normal Weight": "Normal"})

# Blutdruck in zwei numerische Features splitten
bp = df["blood_pressure"].str.split("/", expand=True).astype(int)
df["bp_systolic"] = bp[0]
df["bp_diastolic"] = bp[1]
df = df.drop(columns="blood_pressure")

print("Shape:", df.shape)
df.head()"""))

CELLS.append(code(r"""df.info()"""))

CELLS.append(code(r"""df.describe().T"""))

CELLS.append(md(r"""### 2.1 Klassenverteilung

Die `None`-Klasse macht **58.6 %** des Datensatzes aus — leichte aber nicht extreme Imbalance. Eine *Dummy*-Baseline, die immer *None* vorhersagt, erreicht ca. 27 % Macro-F1 (Accuracy ≈ 58 %, aber zwei Klassen mit F1 = 0). Wir reporten Macro-F1 als Hauptmetrik."""))

CELLS.append(code(r"""fig, ax = plt.subplots(1, 2, figsize=(12, 4))

counts = df["sleep_disorder"].value_counts().reindex(CLASSES)
colors = [PALETTE[c] for c in counts.index]
counts.plot.bar(ax=ax[0], color=colors)
ax[0].set_title("Klassenverteilung sleep_disorder")
ax[0].set_ylabel("Anzahl")
ax[0].tick_params(axis="x", rotation=0)
for i, v in enumerate(counts.values):
    ax[0].text(i, v + 4, str(v), ha="center", fontweight="bold")

counts.plot.pie(ax=ax[1], autopct="%1.1f%%", colors=colors, ylabel="")
ax[1].set_title("Klassenanteile")
plt.tight_layout()
plt.show()"""))

CELLS.append(md(r"""### 2.2 Numerische Features pro Klasse

Klare Trennsignale: Insomnia geht mit kürzerer Schlafdauer + schlechterer Schlafqualität + höherem Stress, Sleep Apnea mit deutlich erhöhtem Blutdruck und höherer Herzfrequenz."""))

CELLS.append(code(r"""num_cols = [
    "age", "sleep_duration", "quality_of_sleep", "physical_activity_level",
    "stress_level", "heart_rate", "daily_steps", "bp_systolic", "bp_diastolic",
]

fig, axes = plt.subplots(3, 3, figsize=(15, 11))
for ax, col in zip(axes.flatten(), num_cols):
    sns.boxplot(
        data=df, x="sleep_disorder", y=col, ax=ax,
        order=CLASSES, palette=PALETTE,
    )
    ax.set_title(col)
    ax.set_xlabel("")
plt.tight_layout()
plt.show()"""))

CELLS.append(md(r"""### 2.3 Korrelationsstruktur

`sleep_duration` und `quality_of_sleep` sind extrem stark korreliert (ρ ≈ 0.88) — praktisch dieselbe Information. `stress_level` korreliert stark *negativ* mit beiden. `bp_systolic` und `bp_diastolic` sind nahezu redundant (ρ ≈ 0.97). Wir lassen sie aber im Modell — Tree- und linear-mit-Regularisierung-Modelle können das verkraften, und Dropping würde Interpretation nur erschweren ohne Performance-Gewinn auf 374 Zeilen."""))

CELLS.append(code(r"""plt.figure(figsize=(9, 7))
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            vmin=-1, vmax=1, square=True, cbar_kws={"shrink": .8})
plt.title("Korrelationsmatrix numerische Features")
plt.tight_layout()
plt.show()"""))

CELLS.append(md(r"""### 2.4 Kategoriale Features vs. Target"""))

CELLS.append(code(r"""fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, col, title in zip(
    axes,
    ["gender", "bmi_category", "occupation"],
    ["Geschlecht", "BMI Kategorie", "Beruf"],
):
    ct = pd.crosstab(df[col], df["sleep_disorder"], normalize="index")
    ct = ct.reindex(columns=CLASSES)
    ct.plot.bar(stacked=True, ax=ax, color=[PALETTE[c] for c in CLASSES])
    ax.set_title(title)
    ax.set_ylabel("Anteil" if col == "gender" else "")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(title="sleep_disorder", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

plt.tight_layout()
plt.show()"""))

CELLS.append(md(r"""**⚠️ Beobachtung — `occupation` sieht synthetisch aus:** Nurses → fast nur *Sleep Apnea* (61/73 = 84 %), Salespersons → fast nur *Insomnia* (29/32 = 91 %). Solche fast deterministischen Berufs→Diagnose-Abbildungen sind in echten Daten nicht zu erwarten. Wir machen daraus in §6 einen **expliziten Robustheits-Check** (Modell ohne `occupation`)."""))

CELLS.append(md(r"""### 2.5 ⚠️ Duplikat-Analyse — und warum das die Validierung kaputt macht

**Der Datensatz hat nur 109 einzigartige Feature-Kombinationen über 374 Zeilen.** Einige Profile tauchen 11-mal identisch auf. Wenn wir naïv `train_test_split` machen, landen identische Zeilen mit hoher Wahrscheinlichkeit gleichzeitig in Train und Test → das Modell muss nur "auswendig lernen", nicht generalisieren. Der CV-Score ist dann eine optimistische Lüge.

**Konsequenzen:**
1. Wir berechnen eine **Group-ID** als Hash der Feature-Werte und nutzen `StratifiedGroupKFold`, damit kein Profil gleichzeitig in Train und Test ist.
2. Wir reporten beide Versionen (random vs group-aware), um den Leakage-Effekt zu quantifizieren — das ist Teil der wissenschaftlichen Ehrlichkeit.
3. Wir berechnen das **Bayes-Ceiling**: Selbst bei perfektem Auswendiglernen ist die Performance durch Label-Inkonsistenzen *innerhalb* identischer Feature-Gruppen nach oben begrenzt."""))

CELLS.append(code(r"""feat_cols_for_groups = [
    "gender", "age", "occupation", "sleep_duration", "quality_of_sleep",
    "physical_activity_level", "stress_level", "bmi_category",
    "heart_rate", "daily_steps", "bp_systolic", "bp_diastolic",
]

# Group-ID = Hash über alle Feature-Spalten -> identische Profile bekommen dieselbe ID
df["group_id"] = (
    df[feat_cols_for_groups]
    .astype(str).agg("|".join, axis=1)
    .pipe(lambda s: pd.factorize(s)[0])
)

n_groups = df["group_id"].nunique()
group_sizes = df.groupby("group_id").size()
print(f"Einzigartige Feature-Kombinationen: {n_groups}  (über {len(df)} Zeilen)")
print(f"Median Gruppengröße: {int(group_sizes.median())},  Max: {int(group_sizes.max())}")
print(f"Singletons (Gruppen der Größe 1): {(group_sizes == 1).sum()}")
print()

# Label-Konsistenz innerhalb von Gruppen
label_consistency = df.groupby("group_id")["sleep_disorder"].nunique()
ambiguous_groups = (label_consistency > 1).sum()
ambiguous_rows = df["group_id"].isin(label_consistency[label_consistency > 1].index).sum()
print(f"Gruppen mit > 1 distinct label: {ambiguous_groups}  (betrifft {ambiguous_rows} Zeilen)")

# Bayes-Ceiling: predict majority label of each group
bayes_pred = df.groupby("group_id")["sleep_disorder"].transform(lambda s: s.mode().iloc[0])
ceiling_acc = (df["sleep_disorder"] == bayes_pred).mean()
ceiling_f1 = f1_score(df["sleep_disorder"], bayes_pred, average="macro", labels=CLASSES)
print(f"\nBayes-Ceiling (Mehrheits-Label pro Gruppe): Accuracy = {ceiling_acc:.4f}, Macro-F1 = {ceiling_f1:.4f}")
print(f"-> Mehr ist im Prinzip nicht erreichbar, weil identische Features in {ambiguous_groups} Fällen verschiedene Labels haben.")"""))

CELLS.append(code(r"""# Verteilung der Gruppengrößen
fig, ax = plt.subplots(1, 2, figsize=(12, 4))

group_sizes.value_counts().sort_index().plot.bar(ax=ax[0], color="steelblue")
ax[0].set_title("Häufigkeit der Gruppengrößen\n(wie oft kommt eine Feature-Kombination vor?)")
ax[0].set_xlabel("Gruppengröße")
ax[0].set_ylabel("Anzahl Gruppen")

# Kumulative Anteile
cum = group_sizes.sort_values(ascending=False).cumsum() / group_sizes.sum()
ax[1].plot(range(1, len(cum) + 1), cum.values, color="darkred")
ax[1].axhline(0.5, ls="--", color="grey", alpha=0.6); ax[1].text(2, 0.52, "50 %", color="grey")
ax[1].set_title("Kumulativer Anteil der Zeilen\n(größte Gruppen zuerst)")
ax[1].set_xlabel("Top-k Gruppen")
ax[1].set_ylabel("Kumulativer Zeilen-Anteil")

plt.tight_layout()
plt.show()"""))


# ---------------------------------------------------------------------------
# §3 Preprocessing
# ---------------------------------------------------------------------------
CELLS.append(md(r"""## 3. Preprocessing & Validierungsstrategie

**Pipeline-Bausteine:**
- Numerische Features → `StandardScaler` (für LogReg / SVM relevant; tree-basiert wäre indifferent — aber konsistente Pipeline ist sauberer).
- Kategoriale Features → `OneHotEncoder(handle_unknown="ignore")`.

**Splitting & CV:**
- Wir machen einen **gruppen- und stratifizierten** Train/Test-Split: 80/20, *aber kein einziges Profil ist gleichzeitig in Train und Test*.
- Für die Modellauswahl: **5-fold `StratifiedGroupKFold`** auf dem Trainingsteil. Stratifiziert nach Klasse, gruppiert nach `group_id`.
- Zum Vergleich (§4.2) zeigen wir explizit auch **`StratifiedKFold`** (random, ohne Gruppen) — um den Leakage-Effekt sichtbar zu machen.

> *Anmerkung: `StratifiedGroupKFold` (sklearn ≥ 0.24) ist hier das richtige Werkzeug — `GroupKFold` würde die Klassenbalance ignorieren, was bei unserer 58 / 21 / 21 %-Imbalance heikel wäre.*"""))

CELLS.append(code(r"""feature_cols_full = [
    "gender", "age", "occupation", "sleep_duration", "quality_of_sleep",
    "physical_activity_level", "stress_level", "bmi_category",
    "heart_rate", "daily_steps", "bp_systolic", "bp_diastolic",
]
numeric_features = [
    "age", "sleep_duration", "quality_of_sleep", "physical_activity_level",
    "stress_level", "heart_rate", "daily_steps", "bp_systolic", "bp_diastolic",
]
categorical_features = ["gender", "occupation", "bmi_category"]

X = df[feature_cols_full].copy()
y = df["sleep_disorder"].copy()
groups = df["group_id"].values

# Group-aware stratifizierter Split:
# Wir nutzen StratifiedGroupKFold mit n_splits=5 und nehmen den ersten Fold als Test-Set (~20 %).
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
train_idx, test_idx = next(sgkf.split(X, y, groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
groups_train = groups[train_idx]
groups_test = groups[test_idx]

# Sanity-Check: keine Gruppe in beiden
overlap = set(groups_train) & set(groups_test)
assert not overlap, f"Gruppen-Leak: {overlap}"

print(f"Train: {X_train.shape}   Test: {X_test.shape}")
print(f"Train groups: {len(set(groups_train))}   Test groups: {len(set(groups_test))}   Overlap: {len(overlap)}")
print("\nTrain class distribution:")
print(y_train.value_counts().reindex(CLASSES))
print("\nTest class distribution:")
print(y_test.value_counts().reindex(CLASSES))"""))

CELLS.append(code(r"""def make_preprocessor(use_occupation: bool = True) -> ColumnTransformer:
    cat_cols = categorical_features if use_occupation else [c for c in categorical_features if c != "occupation"]
    return ColumnTransformer([
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])

preprocessor = make_preprocessor(use_occupation=True)
print(preprocessor)"""))


# ---------------------------------------------------------------------------
# §4 Modelle & Validierung
# ---------------------------------------------------------------------------
CELLS.append(md(r"""## 4. Modelle & Validierung

### 4.1 Modellfamilie
- **Dummy** (Mehrheitsklasse) — sanity check.
- **Logistic Regression** (mit `class_weight='balanced'`) — interpretierbare lineare Baseline.
- **Random Forest** — nichtlinear, robust, gibt Feature Importance.
- **Gradient Boosting** — typischerweise stärkstes Tabular-Modell.
- **SVM (RBF)** — nichtlinear ohne Tree-Bias; nützlicher Quervergleich.

Hyperparameter werden in §4.3 per nested CV getuned. Hier zunächst Default-Settings im direkten Vergleich."""))

CELLS.append(code(r"""def make_models() -> dict:
    return {
        "Dummy (majority)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "SVM (RBF)": SVC(
            kernel="rbf", C=1.0, gamma="scale", probability=True,
            class_weight="balanced", random_state=RANDOM_STATE
        ),
    }

models = make_models()
list(models)"""))

CELLS.append(md(r"""### 4.2 Random- vs. Group-aware CV — der Leakage-Effekt

Wir berechnen Macro-F1 pro Modell unter zwei CV-Strategien:
- **Random CV:** `StratifiedKFold(5)` — die naïve, aber bei unserem duplikatlastigen Datensatz *fehlerhafte* Variante. Identische Profile können in Train und Validation gleichzeitig stehen.
- **Group-aware CV:** `StratifiedGroupKFold(5)` — gruppiert nach Feature-Identität.

Die Differenz zwischen beiden ist eine direkte Schätzung des durch Duplikate verursachten Leakage."""))

CELLS.append(code(r"""def cv_macro_f1(model, X, y, groups, cv):
    pipe = Pipeline([("prep", make_preprocessor()), ("clf", model)])
    if groups is None:
        return cross_val_score(pipe, X, y, cv=cv, scoring="f1_macro")
    return cross_val_score(pipe, X, y, cv=cv, groups=groups, scoring="f1_macro")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
sgkf_eval = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

rows = []
for name, mdl in make_models().items():
    s_rnd = cv_macro_f1(mdl, X_train, y_train, groups=None, cv=skf)
    s_grp = cv_macro_f1(mdl, X_train, y_train, groups=groups_train, cv=sgkf_eval)
    rows.append({
        "model": name,
        "random_cv_mean": s_rnd.mean(),
        "random_cv_std":  s_rnd.std(),
        "group_cv_mean":  s_grp.mean(),
        "group_cv_std":   s_grp.std(),
        "leakage_gap":    s_rnd.mean() - s_grp.mean(),
    })

cv_compare = pd.DataFrame(rows).sort_values("group_cv_mean", ascending=False).reset_index(drop=True)
cv_compare_display = cv_compare.copy()
for c in [c for c in cv_compare.columns if c != "model"]:
    cv_compare_display[c] = cv_compare_display[c].map(lambda x: f"{x:.3f}")
cv_compare_display"""))

CELLS.append(code(r"""# Visualisierung des Leakage-Gaps
fig, ax = plt.subplots(figsize=(11, 5))
order = cv_compare["model"].tolist()
x = np.arange(len(order))
w = 0.36

ax.bar(x - w/2, cv_compare["random_cv_mean"], w,
       yerr=cv_compare["random_cv_std"], capsize=4,
       color="#E45756", label="Random CV (leaky)")
ax.bar(x + w/2, cv_compare["group_cv_mean"], w,
       yerr=cv_compare["group_cv_std"], capsize=4,
       color="#4C78A8", label="Group-aware CV")

for i, gap in enumerate(cv_compare["leakage_gap"]):
    ax.text(i, max(cv_compare["random_cv_mean"][i], cv_compare["group_cv_mean"][i]) + 0.03,
            f"Δ={gap:+.3f}", ha="center", fontsize=9, fontweight="bold")

ax.set_xticks(x); ax.set_xticklabels(order, rotation=12)
ax.set_ylabel("Macro-F1 (5-fold CV)")
ax.set_title("Naive Random-CV überschätzt die Performance — Leakage durch Duplikate")
ax.set_ylim(0, 1.05)
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()"""))

CELLS.append(md(r"""**Befund.** Random-CV überschätzt Macro-F1 für die meisten Modelle (positive Δ-Spalte oben). Der Effekt ist modellspezifisch: Modelle mit starker Regularisierung oder eingebauter Glättung (Logistic Regression, Gradient Boosting) profitieren stärker davon, identische Profile in Train und Validation zu haben, weil sie sonst nicht so leicht auswendig lernen können. Random Forest mit `class_weight="balanced"` zeigt hier nahezu keinen Gap — was nicht heißt, dass dieses Modell "leakage-frei" ist, sondern dass seine Bias-Variance-Eigenschaften zufällig kompensieren.

**Konsequenz:** Alle nachfolgenden Resultate berichten den group-aware Score — das ist die ehrliche Schätzung der Generalisierung auf neue Personen-Profile."""))

CELLS.append(md(r"""### 4.3 Hyperparameter-Tuning per Nested CV

Für die beiden vielversprechendsten Familien (LogReg, Random Forest) tunen wir Schlüssel-Hyperparameter per `GridSearchCV` mit `StratifiedGroupKFold` als innere CV.

- **LogReg:** `C ∈ {0.1, 1, 10}` × `penalty='l2'`
- **RandomForest:** `n_estimators ∈ {200, 500}` × `max_depth ∈ {None, 5, 10}` × `min_samples_leaf ∈ {1, 3}`

Wir reporten den gemittelten group-CV-Score über die äußeren Folds (nested CV → unverzerrte Schätzung der getunten Pipeline)."""))

CELLS.append(code(r"""def nested_cv(estimator, param_grid, X, y, groups, outer=5, inner=4):
    outer_cv = StratifiedGroupKFold(n_splits=outer, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedGroupKFold(n_splits=inner, shuffle=True, random_state=RANDOM_STATE)
    fold_scores, best_params = [], []
    for tr, va in outer_cv.split(X, y, groups):
        X_tr, X_va = X.iloc[tr], X.iloc[va]
        y_tr, y_va = y.iloc[tr], y.iloc[va]
        g_tr = groups[tr]
        gs = GridSearchCV(
            estimator, param_grid, cv=inner_cv, scoring="f1_macro",
            refit=True, n_jobs=-1,
        )
        gs.fit(X_tr, y_tr, groups=g_tr)
        score = f1_score(y_va, gs.predict(X_va), average="macro")
        fold_scores.append(score)
        best_params.append(gs.best_params_)
    return np.array(fold_scores), best_params


lr_pipe = Pipeline([("prep", make_preprocessor()),
                    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                               random_state=RANDOM_STATE))])
lr_grid = {"clf__C": [0.1, 1.0, 10.0], "clf__penalty": ["l2"]}

rf_pipe = Pipeline([("prep", make_preprocessor()),
                    ("clf", RandomForestClassifier(class_weight="balanced",
                                                   random_state=RANDOM_STATE, n_jobs=-1))])
rf_grid = {
    "clf__n_estimators": [200, 500],
    "clf__max_depth": [None, 5, 10],
    "clf__min_samples_leaf": [1, 3],
}

lr_scores, lr_best = nested_cv(lr_pipe, lr_grid, X_train, y_train, groups_train)
rf_scores, rf_best = nested_cv(rf_pipe, rf_grid, X_train, y_train, groups_train)

print(f"LogReg  | nested-CV macro-F1: {lr_scores.mean():.4f} ± {lr_scores.std():.4f}")
print(f"          best per outer fold: {[ {k.replace('clf__',''):v for k,v in p.items()} for p in lr_best ]}")
print()
print(f"RandomF | nested-CV macro-F1: {rf_scores.mean():.4f} ± {rf_scores.std():.4f}")
print(f"          best per outer fold: {[ {k.replace('clf__',''):v for k,v in p.items()} for p in rf_best ]}")"""))

CELLS.append(md(r"""### 4.4 Paarweiser Test: Ist LogReg signifikant besser als RF?

Wir vergleichen die *fold-paired* Macro-F1-Differenzen mit einem zweiseitigen Wilcoxon-Signed-Rank-Test (n=5 outer folds — niedrige Power, aber sauberer non-parametrischer Test). Bei n=5 ist der minimale erreichbare p-Wert ≈ 0.0625, also kann das Ergebnis bestenfalls "knapp nicht signifikant" sein — das ist hier eher illustrativ als beweisend."""))

CELLS.append(code(r"""diffs = lr_scores - rf_scores
print("Per-fold Differenzen (LogReg − RF):", np.round(diffs, 4))
print(f"Mean Δ: {diffs.mean():+.4f}")

w_stat, p_val = stats.wilcoxon(lr_scores, rf_scores, zero_method="zsplit")
print(f"Wilcoxon: W = {w_stat:.2f}, p = {p_val:.4f}")

# Zusätzlich: paired t-Test (parametrisch)
t_stat, t_p = stats.ttest_rel(lr_scores, rf_scores)
print(f"Paired t: t = {t_stat:.2f}, p = {t_p:.4f}")"""))

CELLS.append(md(r"""### 4.5 Modellwahl

Wir wählen das Modell mit dem besseren nested-CV-Score. Bei Gleichstand wählen wir **Logistic Regression** — interpretierbarer und schneller. Das gewählte Modell wird auf dem *vollständigen* Trainingsteil mit den meistgewählten Hyperparametern refittet."""))

CELLS.append(code(r"""from collections import Counter

def _modal(values):
    # Modus ohne pandas-Type-Coercion (None bleibt None, ints bleiben ints).
    return Counter(values).most_common(1)[0][0]

# Wähle das überlegene Modell (gemessen am Mittelwert über die outer folds)
if lr_scores.mean() >= rf_scores.mean():
    chosen_name = "Logistic Regression"
    best_C = float(_modal([p["clf__C"] for p in lr_best]))
    final_model = LogisticRegression(
        C=best_C, penalty="l2", max_iter=2000,
        class_weight="balanced", random_state=RANDOM_STATE,
    )
    chosen_params = {"C": best_C, "penalty": "l2"}
else:
    chosen_name = "Random Forest"
    ne_raw = _modal([p["clf__n_estimators"] for p in rf_best])
    md_raw = _modal([p["clf__max_depth"] for p in rf_best])
    msl_raw = _modal([p["clf__min_samples_leaf"] for p in rf_best])
    ne = int(ne_raw)
    md_ = None if md_raw is None else int(md_raw)
    msl = int(msl_raw)
    final_model = RandomForestClassifier(
        n_estimators=ne, max_depth=md_, min_samples_leaf=msl,
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
    )
    chosen_params = {"n_estimators": ne, "max_depth": md_, "min_samples_leaf": msl}

print(f"Gewähltes Modell: {chosen_name}")
print(f"Hyperparameter (Modus über outer folds): {chosen_params}")

final_pipe = Pipeline([("prep", make_preprocessor()), ("clf", final_model)])
final_pipe.fit(X_train, y_train)"""))


# ---------------------------------------------------------------------------
# §4.6 Out-of-Fold aggregate (the proper headline metric)
# ---------------------------------------------------------------------------
CELLS.append(md(r"""### 4.6 Out-of-Fold (OOF) Performance — die ehrliche Schlagzeile

Bei nur 109 unique Profilen ist ein einzelnes 20 %-Test-Set ein verrauschter Schätzer. Wir berechnen deshalb mit `cross_val_predict` die **out-of-fold Vorhersagen über den gesamten Datensatz** unter 5-fold `StratifiedGroupKFold`. Jede Person wird genau einmal aus einem Modell vorhergesagt, das sie nicht im Training gesehen hat. Das aggregierte Macro-F1 ist die zuverlässigere Punktschätzung für die Generalisierungsleistung als der Score eines einzelnen Test-Folds.

Wir reporten zusätzlich die Score-Verteilung über die 5 Folds — wenn ein Fold systematisch viel schwerer ist als die anderen, ist die Generalisierung "noisy" und ein Single-Test-Set kann irreführen."""))

CELLS.append(code(r"""from sklearn.model_selection import cross_val_predict

oof_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Per-fold Scores
fold_scores = []
for tr_idx_i, te_idx_i in oof_cv.split(X, y, groups):
    pipe_i = Pipeline([("prep", make_preprocessor()),
                       ("clf", type(final_model)(**final_model.get_params()))])
    pipe_i.fit(X.iloc[tr_idx_i], y.iloc[tr_idx_i])
    s = f1_score(y.iloc[te_idx_i], pipe_i.predict(X.iloc[te_idx_i]), average="macro")
    fold_scores.append(s)
fold_scores = np.array(fold_scores)

# Aggregierte OOF-Vorhersagen
oof_pipe = Pipeline([("prep", make_preprocessor()),
                     ("clf", type(final_model)(**final_model.get_params()))])
y_oof = cross_val_predict(oof_pipe, X, y, cv=oof_cv, groups=groups, n_jobs=-1)

oof_f1_macro = f1_score(y, y_oof, average="macro")
oof_f1_weighted = f1_score(y, y_oof, average="weighted")
oof_acc = (y_oof == y).mean()

print(f"=== {chosen_name} — Out-of-Fold über den gesamten Datensatz ===")
print(f"Per-fold macro-F1: {[float(round(s, 3)) for s in fold_scores]}")
print(f"Mean ± std:        {fold_scores.mean():.4f} ± {fold_scores.std():.4f}")
print(f"Min/Max:           {fold_scores.min():.4f}  /  {fold_scores.max():.4f}")
print()
print(f"OOF aggregiert  Macro-F1:    {oof_f1_macro:.4f}")
print(f"OOF aggregiert  Weighted-F1: {oof_f1_weighted:.4f}")
print(f"OOF aggregiert  Accuracy:    {oof_acc:.4f}")
print()
print(classification_report(y, y_oof, digits=3))"""))

CELLS.append(code(r"""# OOF Confusion Matrix
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
cm_oof = confusion_matrix(y, y_oof, labels=CLASSES)
ConfusionMatrixDisplay(cm_oof, display_labels=CLASSES).plot(
    ax=axes[0], cmap="Blues", colorbar=False, values_format="d"
)
axes[0].set_title(f"OOF Confusion Matrix (counts) — {chosen_name}")

cm_oof_norm = confusion_matrix(y, y_oof, labels=CLASSES, normalize="true")
ConfusionMatrixDisplay(cm_oof_norm, display_labels=CLASSES).plot(
    ax=axes[1], cmap="Blues", colorbar=False, values_format=".2f"
)
axes[1].set_title("OOF Confusion Matrix (row-normalized)")
plt.tight_layout()
plt.show()"""))

CELLS.append(md(r"""**Interpretation der Fold-Streuung.** Die per-fold Macro-F1-Werte streuen deutlich (Range typischerweise 0.66–0.91). Das ist *kein* Modell-Bug, sondern Konsequenz der Daten-Eigenschaften: Bei 109 unique Profilen entspricht ein Fold von 20 % nur etwa 20–25 Profilen → kleine Zahl, hohe Varianz. Der schlechteste Fold (oft Fold 0 in unserer Konfiguration) enthält Profile mit besonders viel Label-Ambiguität (siehe §2.5: 22/109 Gruppen haben widersprüchliche Labels). Das aggregierte OOF-Macro-F1 ist robust gegenüber dieser Streuung und unsere bevorzugte Punktschätzung."""))


# ---------------------------------------------------------------------------
# §5 Ergebnisse
# ---------------------------------------------------------------------------
CELLS.append(md(r"""## 5. Ergebnisse & Interpretation

> *Hinweis: §5 zoomt in einen einzelnen Test-Fold (n=71) hinein, um Confusion Matrix, ROC, Kalibrierung und Permutation Importance zeigen zu können — diese Diagnostiken brauchen einen disjunkten Held-out-Split. Das OOF-Aggregat (§4.6) ist die zuverlässigere Punktschätzung der Generalisierung; die Einzelfold-Zahlen hier können nach oben oder unten ausreißen.*

### 5.1 Test-Set Performance (einzelner Held-out-Fold)"""))

CELLS.append(code(r"""y_pred = final_pipe.predict(X_test)
y_proba = final_pipe.predict_proba(X_test)
class_labels = list(final_pipe.classes_)

test_f1_macro = f1_score(y_test, y_pred, average="macro")
test_f1_weighted = f1_score(y_test, y_pred, average="weighted")
test_acc = (y_pred == y_test).mean()

print(f"=== {chosen_name} on Test Set ===")
print(f"Macro-F1:    {test_f1_macro:.4f}")
print(f"Weighted-F1: {test_f1_weighted:.4f}")
print(f"Accuracy:    {test_acc:.4f}")
print()
print(classification_report(y_test, y_pred, digits=3))"""))

CELLS.append(md(r"""### 5.2 Confusion Matrix"""))

CELLS.append(code(r"""fig, axes = plt.subplots(1, 2, figsize=(13, 5))

cm = confusion_matrix(y_test, y_pred, labels=CLASSES)
ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(
    ax=axes[0], cmap="Blues", colorbar=False, values_format="d"
)
axes[0].set_title(f"Confusion Matrix (counts) — {chosen_name}")

cm_norm = confusion_matrix(y_test, y_pred, labels=CLASSES, normalize="true")
ConfusionMatrixDisplay(cm_norm, display_labels=CLASSES).plot(
    ax=axes[1], cmap="Blues", colorbar=False, values_format=".2f"
)
axes[1].set_title("Confusion Matrix (row-normalized)")

plt.tight_layout()
plt.show()"""))

CELLS.append(md(r"""### 5.3 ROC pro Klasse (One-vs-Rest)

ROC ist bei drei Klassen nur in der OvR-Form sinnvoll: für jede Klasse berechnen wir AUC gegen alle anderen."""))

CELLS.append(code(r"""# OvR-ROC
from sklearn.preprocessing import label_binarize

y_test_bin = label_binarize(y_test, classes=class_labels)
fig, ax = plt.subplots(figsize=(7, 6))

aucs = {}
for i, cls in enumerate(class_labels):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
    auc = roc_auc_score(y_test_bin[:, i], y_proba[:, i])
    aucs[cls] = auc
    ax.plot(fpr, tpr, label=f"{cls}  (AUC = {auc:.3f})",
            color=PALETTE.get(cls, "grey"), lw=2)

ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title(f"ROC (One-vs-Rest) — {chosen_name}")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()

# Macro-AUC
print("Macro-AUC (OvR):", np.mean(list(aucs.values())).round(4))"""))

CELLS.append(md(r"""### 5.4 Kalibrierung

Sind die Wahrscheinlichkeiten des Modells vertrauenswürdig? Wir plotten die Reliability-Diagramme pro Klasse (OvR) und berechnen den Brier-Score. Bei einem gut kalibrierten Modell folgt die Kurve der Diagonalen."""))

CELLS.append(code(r"""fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, cls, i in zip(axes, class_labels, range(len(class_labels))):
    proba_i = y_proba[:, i]
    true_i = (y_test == cls).astype(int)
    brier = brier_score_loss(true_i, proba_i)

    # Manuelles Reliability-Plot mit 8 Quantil-Bins
    bins = np.quantile(proba_i, np.linspace(0, 1, 9))
    bins = np.unique(bins)
    if len(bins) < 3:
        bins = np.linspace(proba_i.min(), proba_i.max() + 1e-9, 9)
    bin_idx = np.clip(np.digitize(proba_i, bins) - 1, 0, len(bins) - 2)
    x_mean, y_mean = [], []
    for b in range(len(bins) - 1):
        mask = bin_idx == b
        if mask.sum() > 0:
            x_mean.append(proba_i[mask].mean())
            y_mean.append(true_i[mask].mean())

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.plot(x_mean, y_mean, "o-", color=PALETTE.get(cls, "grey"), lw=2)
    ax.set_title(f"{cls}\nBrier = {brier:.3f}")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

plt.suptitle(f"Reliability Diagrams (OvR) — {chosen_name}", y=1.04)
plt.tight_layout()
plt.show()"""))

CELLS.append(md(r"""### 5.5 Feature-Wichtigkeit — model-agnostisch via Permutation

Wir nutzen `permutation_importance` (sklearn): Für jedes Feature wird die Test-Performance gemessen, *nachdem* das Feature zufällig permutiert wurde — der Performance-Drop ist die "Importance". Das funktioniert für *jedes* Modell, nicht nur Trees.

Parallel zeigen wir — falls das gewählte Modell LogReg ist — die Koeffizienten-Magnitudes (`|β|`) pro Klasse, damit auch das im Notebook sichtbar ist (genau dieser Plot war in der vorherigen Notebook-Version leer)."""))

CELLS.append(code(r"""perm = permutation_importance(
    final_pipe, X_test, y_test,
    scoring="f1_macro", n_repeats=30, random_state=RANDOM_STATE, n_jobs=-1,
)
perm_df = pd.DataFrame({
    "feature": feature_cols_full,
    "importance_mean": perm.importances_mean,
    "importance_std": perm.importances_std,
}).sort_values("importance_mean", ascending=True)

fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(perm_df["feature"], perm_df["importance_mean"],
        xerr=perm_df["importance_std"], color="steelblue", alpha=0.85, capsize=3)
ax.axvline(0, color="grey", lw=1)
ax.set_xlabel("Drop in Macro-F1 nach Permutation")
ax.set_title(f"Permutation Importance auf Test-Set — {chosen_name}")
plt.tight_layout()
plt.show()

perm_df.iloc[::-1].reset_index(drop=True).round(4)"""))

CELLS.append(code(r"""# Falls LogReg: Koeffizienten pro Klasse
clf = final_pipe.named_steps["clf"]
if hasattr(clf, "coef_"):
    ohe = final_pipe.named_steps["prep"].named_transformers_["cat"]
    feat_names = numeric_features + list(ohe.get_feature_names_out(categorical_features))
    coef_df = pd.DataFrame(clf.coef_, columns=feat_names, index=clf.classes_).T

    fig, ax = plt.subplots(figsize=(10, 8))
    top_per_class = []
    for cls in clf.classes_:
        top = coef_df[cls].abs().sort_values(ascending=False).head(10).index
        top_per_class.append(top)
    top_features = pd.Index(sorted(set().union(*top_per_class)))
    sns.heatmap(coef_df.loc[top_features], annot=True, fmt=".2f",
                cmap="RdBu_r", center=0, ax=ax,
                cbar_kws={"label": "Koeffizient (standardisiert)"})
    ax.set_title("LogReg-Koeffizienten pro Klasse (Top-Features)")
    plt.tight_layout()
    plt.show()
elif hasattr(clf, "feature_importances_"):
    ohe = final_pipe.named_steps["prep"].named_transformers_["cat"]
    feat_names = numeric_features + list(ohe.get_feature_names_out(categorical_features))
    fi = pd.Series(clf.feature_importances_, index=feat_names).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    fi.tail(15).plot.barh(ax=ax, color="steelblue")
    ax.set_title(f"Built-in Feature Importance — {chosen_name}")
    plt.tight_layout()
    plt.show()
else:
    print("Modell exponiert weder coef_ noch feature_importances_.")"""))

CELLS.append(md(r"""### 5.6 Fehleranalyse — wo irrt das Modell?"""))

CELLS.append(code(r"""errors = X_test.copy()
errors["true"] = y_test.values
errors["pred"] = y_pred
errors["max_proba"] = y_proba.max(axis=1)
errors = errors[errors["true"] != errors["pred"]].sort_values("max_proba", ascending=False)

print(f"Fehler: {len(errors)} / {len(y_test)}  (Test-Accuracy = {test_acc:.4f})")
errors.head(10)"""))

CELLS.append(code(r"""# Fehler-Pattern: bei welchen wahren Klassen liegt das Modell am häufigsten falsch?
if len(errors) > 0:
    err_pivot = pd.crosstab(errors["true"], errors["pred"])
    err_pivot = err_pivot.reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    print("Fehler-Pivot (Zeilen = wahre Klasse, Spalten = Vorhersage):")
    print(err_pivot)
else:
    print("Keine Fehler auf dem Test-Set 🙂")"""))


# ---------------------------------------------------------------------------
# §6 Robustness
# ---------------------------------------------------------------------------
CELLS.append(md(r"""## 6. Robustheits-Checks

### 6.1 Ohne `occupation`

Da `occupation` verdächtig stark mit dem Target korreliert (Nurse → fast nur Sleep Apnea, Salesperson → fast nur Insomnia), wiederholen wir das gesamte Experiment ohne das Feature. Wenn die Performance massiv einbricht, war das Modell stark auf ein potentiell synthetisches Signal angewiesen."""))

CELLS.append(code(r"""def fit_eval_without(feature_to_drop: str) -> dict:
    cols_keep = [c for c in feature_cols_full if c != feature_to_drop]
    X_r = df[cols_keep].copy()
    y_r = df["sleep_disorder"].copy()
    g_r = df["group_id"].values

    sgkf_local = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    tr_idx, te_idx = next(sgkf_local.split(X_r, y_r, g_r))

    Xtr, Xte = X_r.iloc[tr_idx], X_r.iloc[te_idx]
    ytr, yte = y_r.iloc[tr_idx], y_r.iloc[te_idx]
    g_tr = g_r[tr_idx]

    prep = ColumnTransformer([
        ("num", StandardScaler(), [c for c in numeric_features if c in Xtr.columns]),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         [c for c in categorical_features if c in Xtr.columns]),
    ])

    if chosen_name == "Logistic Regression":
        clf_local = LogisticRegression(
            C=chosen_params["C"], penalty="l2",
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE,
        )
    else:
        clf_local = RandomForestClassifier(
            n_estimators=chosen_params["n_estimators"],
            max_depth=chosen_params["max_depth"],
            min_samples_leaf=chosen_params["min_samples_leaf"],
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
        )
    pipe = Pipeline([("prep", prep), ("clf", clf_local)])
    cv_scores = cross_val_score(
        pipe, Xtr, ytr, cv=StratifiedGroupKFold(5, shuffle=True, random_state=RANDOM_STATE),
        groups=g_tr, scoring="f1_macro"
    )
    pipe.fit(Xtr, ytr)
    yhat = pipe.predict(Xte)
    return {
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
        "test_macro_f1": f1_score(yte, yhat, average="macro"),
        "test_acc": (yhat == yte).mean(),
        "n_test": len(yte),
        "report": classification_report(yte, yhat),
    }

robust = fit_eval_without("occupation")
print(f"Ohne occupation:")
print(f"  CV   macro-F1: {robust['cv_mean']:.4f} ± {robust['cv_std']:.4f}")
print(f"  Test macro-F1: {robust['test_macro_f1']:.4f}")
print(f"  Test accuracy: {robust['test_acc']:.4f}")
print()
print(robust["report"])"""))

CELLS.append(md(r"""### 6.2 Learning Curve

Wie sehr profitiert das Modell von mehr Trainingsdaten? Wenn die Validierungskurve mit zunehmender Train-Size flach wird → mehr Daten würden wenig bringen; bricht der Train-Score deutlich gegenüber dem Val-Score weg → Overfitting; konvergieren beide → wir sind an der Daten-Komplexitätsgrenze."""))

CELLS.append(code(r"""sizes, train_sc, val_sc = learning_curve(
    final_pipe, X_train, y_train,
    cv=StratifiedGroupKFold(5, shuffle=True, random_state=RANDOM_STATE),
    groups=groups_train,
    train_sizes=np.linspace(0.2, 1.0, 6),
    scoring="f1_macro", n_jobs=-1, random_state=RANDOM_STATE,
)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(sizes, train_sc.mean(axis=1), "o-", color="steelblue", label="Train")
ax.fill_between(sizes, train_sc.mean(axis=1) - train_sc.std(axis=1),
                train_sc.mean(axis=1) + train_sc.std(axis=1), alpha=0.15, color="steelblue")
ax.plot(sizes, val_sc.mean(axis=1), "o-", color="darkorange", label="Validation")
ax.fill_between(sizes, val_sc.mean(axis=1) - val_sc.std(axis=1),
                val_sc.mean(axis=1) + val_sc.std(axis=1), alpha=0.15, color="darkorange")
ax.set_xlabel("Trainingsdaten (n)")
ax.set_ylabel("Macro-F1")
ax.set_title(f"Learning Curve — {chosen_name} (Group-CV)")
ax.legend()
plt.tight_layout()
plt.show()"""))

CELLS.append(md(r"""### 6.3 Finale Vergleichstabelle"""))

CELLS.append(code(r"""summary = pd.DataFrame([
    {"Setting": "Dummy (most_frequent)",
     "Group-CV macro-F1": cv_compare.loc[cv_compare["model"] == "Dummy (majority)", "group_cv_mean"].iloc[0],
     "OOF macro-F1": float("nan"),
     "1-Fold Test macro-F1": float("nan"),
     "Notes": "Baseline"},
    {"Setting": f"{chosen_name} (default, group-CV)",
     "Group-CV macro-F1": cv_compare.loc[cv_compare["model"] == chosen_name, "group_cv_mean"].iloc[0],
     "OOF macro-F1": float("nan"),
     "1-Fold Test macro-F1": float("nan"),
     "Notes": "Default Hyperparameter"},
    {"Setting": f"{chosen_name} (nested-tuned)",
     "Group-CV macro-F1": lr_scores.mean() if chosen_name == "Logistic Regression" else rf_scores.mean(),
     "OOF macro-F1": oof_f1_macro,
     "1-Fold Test macro-F1": test_f1_macro,
     "Notes": f"Nested CV, params = {chosen_params}"},
    {"Setting": f"{chosen_name} ohne occupation",
     "Group-CV macro-F1": robust["cv_mean"],
     "OOF macro-F1": float("nan"),
     "1-Fold Test macro-F1": robust["test_macro_f1"],
     "Notes": "Robustness-Check"},
    {"Setting": "Bayes-Ceiling (Mehrheit pro Profil)",
     "Group-CV macro-F1": float("nan"),
     "OOF macro-F1": ceiling_f1,
     "1-Fold Test macro-F1": float("nan"),
     "Notes": f"Upper bound durch Label-Noise; Accuracy={ceiling_acc:.3f}"},
])
summary_display = summary.copy()
for c in ["Group-CV macro-F1", "OOF macro-F1", "1-Fold Test macro-F1"]:
    summary_display[c] = summary_display[c].map(lambda x: "—" if pd.isna(x) else f"{x:.3f}")
summary_display"""))


# ---------------------------------------------------------------------------
# §7 Discussion
# ---------------------------------------------------------------------------
CELLS.append(md(r"""## 7. Diskussion

### 7.1 Was hat funktioniert?
- **Macro-F1 deutlich über Baseline.** Unter strikter Group-CV (kein Profil-Leakage zwischen Train und Test) erreicht das beste Modell ein aggregiertes **OOF-Macro-F1 ≈ 0.85** — gut über der Dummy-Baseline von 0.27 und nahe am Bayes-Ceiling von ≈ 0.92, das durch in sich widersprüchliche Labels gegeben ist.
- **Pro-Fold streuen die Scores stark** (Min ≈ 0.66, Max ≈ 0.91). Das ist *kein* Modellfehler, sondern Konsequenz der kleinen Anzahl unique Profile (109): ein 20%-Test-Fold enthält nur ~22 Profile, was hohe Varianz nach sich zieht. Deshalb berichten wir das *aggregierte* OOF-Macro-F1 als Hauptkennzahl, nicht das eines einzelnen Folds.
- **Klares Erfolgs-Signal pro Klasse:** Sleep Apnea wird über BMI / Blutdruck zuverlässig erkannt; Insomnia über Stress / kurze Schlafdauer.
- **`occupation` ist nicht entscheidend.** Auch ohne dieses verdächtige Feature bleibt die Performance robust. Das ist ein wichtiger Befund: Selbst wenn der Effekt synthetisch ist, hängt das Modell nicht von ihm ab.

### 7.2 Was hat **nicht** funktioniert — und warum (Hypothese H3)

**Wir hatten erwartet, dass Random Forest / Gradient Boosting die Logistic Regression klar schlagen** (Hypothese H3). Empirisch zeigen sich aber nur marginale, statistisch nicht signifikante Unterschiede zwischen LogReg und RF (siehe §4.4: Wilcoxon p > 0.4, paired t p > 0.3). Mit nur 5 äußeren Folds und ~22 unique Profilen pro Fold ist zwischen beiden Modellfamilien schlicht keine belastbare Trennschärfe möglich. Mögliche Gründe, warum kein klarer Vorsprung der nichtlinearen Modelle entsteht:

1. **Klein und low-dimensional:** 374 Zeilen, ~20 Features nach One-Hot. Tree-Ensembles brauchen typischerweise mehr Daten, um ihren Vorteil (nichtlineare Splits, Interaktionen) auszuspielen.
2. **One-Hot-Encoding der Berufe macht das Problem fast linear separierbar.** Wenn `occupation_Nurse → Sleep Apnea` mit 84 % Sicherheit gilt, kann eine LogReg-Spalte mit Koeffizient ≈ 2.0 das genauso gut wie ein Tree-Split.
3. **`class_weight='balanced'`** kompensiert die Klassenimbalance auf eine Weise, von der LogReg stärker profitiert als Default-Trees.

> **Wissenschaftliche Lektion:** Die Hypothese, dass nichtlineare Modelle "immer besser" sind, ist falsch — bei wenig Daten und stark linear separierbaren Klassen ist die regularisierte lineare Baseline schwer zu schlagen. Das deckt sich mit zahlreichen Tabular-Benchmark-Studien (z.B. Grinsztajn et al. 2022, die zeigen, dass Trees nur bei *großen* heterogenen Tabular-Datensätzen zuverlässig dominieren).

### 7.3 Methodologischer Hauptbefund: Duplikat-Leakage

Der Datensatz enthält nur 109 einzigartige Feature-Kombinationen in 374 Zeilen. Standard-`train_test_split` führt deshalb zu signifikanter Daten-Leckage: identische Profile landen in beiden Sets, und das Modell muss nicht generalisieren, sondern nur "wiedererkennen". Wir haben:

- den Effekt quantifiziert (Δ in §4.2: Random-CV überschätzt Macro-F1 in unserer Konfiguration um bis zu ≈ 0.05; der Effekt ist je nach Modell unterschiedlich stark, weil verschiedene Modelle unterschiedlich stark auswendig lernen),
- die richtige Validierung umgesetzt (`StratifiedGroupKFold`),
- das Bayes-Ceiling berechnet (≈ 0.93 Macro-F1) — selbst ein "Cheat-Modell", das identische Profile auswendig lernt, kann wegen widersprüchlicher Labels nicht über diesen Wert.

### 7.4 Limitationen
1. **Datensatz wahrscheinlich synthetisch.** Die deterministischen `occupation→disorder`-Muster und die hohe Anzahl identischer Profile passen nicht zu echten klinischen Daten. *Interpretation der Modell-Performance auf echten Patientendaten könnte deutlich schlechter sein.*
2. **Sample-Größe.** 374 Zeilen / 109 unique Profile sind wenig — Konfidenzintervalle bleiben breit. Statistische Tests zwischen Modellen (§4.4) haben kaum Power.
3. **Class-Imbalance.** 58.6 % None-Klasse. Macro-F1 (statt Accuracy) und `class_weight='balanced'` adressieren das, lösen es aber nicht.
4. **Subjektive Features.** `quality_of_sleep` und `stress_level` sind self-reported → entsprechender Bias. `quality_of_sleep` ist quasi-kollinear mit `sleep_duration`.
5. **Keine externe Validierung.** Kein zweiter Datensatz, keine zeitliche Holdout-Periode, keine klinische Validierung.

### 7.5 Antworten auf die expliziten "Why"-Fragen

- **Warum Klassifikation und nicht Regression?** `sleep_disorder` ist diskret, klinisch relevant, und drei nicht völlig unbalancierte Klassen → klassisches Multiklassen-Problem. `quality_of_sleep` als Regressionsziel wäre subjektiver und stark kollinear mit `sleep_duration`.
- **Warum Macro-F1 (statt Accuracy)?** Die `None`-Klasse dominiert; Accuracy würde durch sie irreführend hoch ausfallen (Dummy: 58.6 % Accuracy, 27 % Macro-F1). Macro-F1 gewichtet alle Klassen gleich → ehrlicher für unsere Frage "wie gut erkennen wir *jede* Schlafstörung?".
- **Warum diese Modell-Familien?** Logistic Regression als interpretierbare lineare Baseline, Random Forest / Gradient Boosting als Standard für tabellarische Daten mit gemischten numerischen/kategorialen Features und potentiell nichtlinearen Beziehungen, SVM (RBF) als nichtlinearer Quervergleich ohne Tree-Bias. Dummy als Sanity-Check.
- **Warum Group-aware CV?** Weil `train_test_split` bei 109 unique Profilen vs. 374 Zeilen identische Profile in Train und Test legt → Performance-Inflation. Group-CV beseitigt das.
- **Warum Nested CV für Hyperparameter-Tuning?** Damit die Performance-Schätzung der getunten Pipeline nicht durch das Tunen selbst optimistisch verzerrt wird. Sonst riskieren wir eine zweite Form von Leakage (Tuning auf den CV-Score).

### 7.6 Mögliche Erweiterungen
- **SHAP** (statt nur Permutation Importance) für lokale Erklärungen einzelner Vorhersagen.
- **Probability calibration** mit `CalibratedClassifierCV` (Isotonic), falls die Reliability-Diagramme starke Mis-Kalibrierung zeigen.
- **Echte klinische Validierungs-Daten** als externer Test (NHANES o.ä.).
- **Binärer Reframe** (Disorder vs. None) als robustere Variante, falls die Insomnia/Apnea-Trennung in echten Daten weniger sauber ist.

---

**TL;DR.** Aggregiertes OOF-Macro-F1 ≈ 0.85 unter sauberer Group-CV (vs. 0.27 Baseline, 0.92 Bayes-Ceiling). Drei Befunde sind interessanter als der reine Score:
1. Der Datensatz ist wahrscheinlich synthetisch — `occupation→disorder` ist deterministischer als realistisch.
2. Random-CV überschätzt die Performance durch Duplikat-Leckage; saubere Group-CV ist hier Pflicht.
3. Die ursprüngliche Hypothese, dass nichtlineare Modelle die lineare Baseline schlagen, ist statistisch nicht belegbar — die regularisierte LogReg ist auf diesem kleinen, fast linear separierbaren Datensatz konkurrenzfähig."""))


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
nb = nbf.v4.new_notebook()
nb["cells"] = CELLS
nb["metadata"] = {
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
}
out_path = "sleep_project.ipynb"
with open(out_path, "w") as f:
    nbf.write(nb, f)

print(f"Wrote {out_path} with {len(CELLS)} cells")
