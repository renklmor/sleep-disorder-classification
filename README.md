# Sleep Disorder Classification

Three-class classification of sleep disorders (None / Insomnia / Sleep Apnea) from lifestyle
and health data, with a focus on **honest evaluation**: the dataset contains many duplicate
profiles, and a naive train/test split overstates model quality.

Course project, *Machine Learning & Data Mining*, ZHAW (spring 2026).

**Stack:** Python · scikit-learn · pandas · matplotlib/seaborn · SciPy

## Key findings

- **Macro-F1 ≈ 0.85** (out-of-fold, 5-fold group-aware CV). Dummy baseline ≈ 0.27,
  Bayes ceiling ≈ 0.92, so the model is close to the theoretical maximum.
- **The data is heavily duplicated**: 374 rows, only 109 unique feature combinations.
  A naive `train_test_split` overestimates Macro-F1 by up to 0.05 because identical profiles
  leak from train into validation. The notebook measures this and switches to
  `StratifiedGroupKFold`.
- **`occupation` is suspiciously deterministic** (Nurse → Sleep Apnea 84 %, Salesperson →
  Insomnia 91 %). Without it the model is only marginally worse, so it does not depend on
  this likely synthetic effect.
- **Nonlinear did not beat linear.** Random Forest and Logistic Regression are statistically
  indistinguishable here (paired Wilcoxon, p > 0.4). On small, near-linearly-separable
  tabular data, a regularized linear model is hard to beat.

## Files

| File | Purpose |
|---|---|
| `sleep_project_executed.ipynb` | Full analysis with all outputs (figures, tables, scores). **Start here.** |
| `sleep_project.ipynb` | Same notebook without outputs. |
| `build_notebook.py` | Generates `sleep_project.ipynb` from Python source. |
| `sleep.csv` | Dataset: 374 individuals × 12 features + target. |

## Notebook outline

1. **Learning task & hypotheses**: task definition, why classification, success criterion.
2. **EDA**: class balance, distributions, correlations, categorical structure,
   duplicate and Bayes-ceiling analysis.
3. **Preprocessing & validation strategy**: `ColumnTransformer`, group IDs, group-aware split.
4. **Models & validation**: random vs. group-aware CV side by side, nested CV for tuning,
   paired Wilcoxon test, out-of-fold aggregate.
5. **Results & interpretation**: confusion matrix, one-vs-rest ROC, reliability diagrams,
   permutation importance, logistic-regression coefficients, error analysis.
6. **Robustness**: without `occupation`, learning curve, summary table.
7. **Discussion**: what worked, what did not, limitations.

## Reproduce

```bash
pip install "scikit-learn>=1.4" "pandas>=2.2" matplotlib seaborn scipy nbconvert ipykernel

python3 build_notebook.py                      # regenerate the notebook
jupyter nbconvert --to notebook --execute sleep_project.ipynb \
    --output sleep_project_executed.ipynb \
    --ExecutePreprocessor.timeout=600          # run end to end (≈ 2 min)
```

- Random seed `42` everywhere.
- All splits: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`.
- Hyperparameters via nested CV (outer 5 group folds, inner 4, `GridSearchCV` on `f1_macro`).
- The single test fold shown in section 5 is the hardest of the five (Macro-F1 ≈ 0.66);
  section 4.6 reports the aggregate across all folds.

## Data

`sleep.csv` was provided by the course. It matches the public, synthetic
*Sleep Health and Lifestyle* dataset from Kaggle and contains no real patient data.
