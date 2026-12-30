"""
CVD research pipeline: trains and compares ML models, then compares explainability methods.

    python cvd_experiments.py --data cardio_train.csv --out results

Stages (run in order; finished work is cached in <out>/cache, so a stopped run continues):
    models   tune, cross-validate and test every model
    xai      compare SHAP, LIME and other explanation methods on the tuned XGBoost
    report   build every table (CSV, LaTeX, Markdown) and figure (PNG 300 dpi, PDF)

Rules followed so the numbers can be published:
  * The test set is used once, for final scoring. Tuning, calibration and thresholds use training data only.
  * Every model sees the same split and the same tuning folds.
  * AUC intervals and comparisons use DeLong's method, with Holm correction.
"""
import argparse
import json
import platform
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm, rankdata, spearmanr
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
                             matthews_corrcoef, precision_recall_curve, precision_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
SEED = 42
FEATURES = ["age_years", "gender", "height", "weight", "bmi", "ap_hi", "ap_lo", "pulse_pressure",
            "cholesterol", "gluc", "smoke", "alco", "active"]
NICE = {"age_years": "Age", "gender": "Sex", "height": "Height", "weight": "Weight", "bmi": "BMI",
        "ap_hi": "Systolic BP", "ap_lo": "Diastolic BP", "pulse_pressure": "Pulse pressure",
        "cholesterol": "Cholesterol", "gluc": "Glucose", "smoke": "Smoking", "alco": "Alcohol", "active": "Activity"}

# Medically consistent model: risk may not fall when one of these worsens (+1), or rise with activity (-1).
# Diastolic BP is left free on purpose: at a given systolic BP, a low diastolic (wide pulse pressure) can mean
# higher risk in older adults, so no single direction is safe to force.
CONSTRAINTS = {"age_years": 1, "gender": 0, "height": 0, "weight": 1, "bmi": 1, "ap_hi": 1, "ap_lo": 0,
               "pulse_pressure": 1, "cholesterol": 1, "gluc": 1, "smoke": 1, "alco": 1, "active": -1}
assert list(CONSTRAINTS) == FEATURES


# ---------------------------------------------------------------- data
def load(path):
    """Same cleaning and split as the original notebook, so results stay comparable with it."""
    df = pd.read_csv(path, sep=";")
    n_raw = len(df)
    df["age_years"] = (df["age"] / 365.25).round(1)
    df = df[df.ap_hi.between(80, 250) & df.ap_lo.between(40, 200) & (df.ap_hi > df.ap_lo)]
    n_bp = len(df)
    df = df[df.height.between(*df.height.quantile([.005, .995])) & df.weight.between(*df.weight.quantile([.005, .995]))]
    df["bmi"] = df.weight / (df.height / 100) ** 2
    df["pulse_pressure"] = df.ap_hi - df.ap_lo
    X, y = df[FEATURES].astype(float).reset_index(drop=True), df["cardio"].reset_index(drop=True)
    parts = train_test_split(X, y, test_size=.2, random_state=SEED, stratify=y)
    return (*parts, {"Raw records": n_raw, "After blood pressure checks": n_bp, "After height and weight trimming": len(df),
                     "Training set": len(parts[0]), "Test set": len(parts[1])})


# ---------------------------------------------------------------- models
def model_zoo(threads):
    """name -> (estimator, search space, number of configurations tried)."""
    from catboost import CatBoostClassifier
    from interpret.glassbox import ExplainableBoostingClassifier
    from lightgbm import LGBMClassifier
    scaled = lambda m: make_pipeline(StandardScaler(), m)
    boost = {"n_estimators": [200, 300, 500], "learning_rate": [.01, .02, .05, .1], "subsample": [.6, .8, 1.0],
             "colsample_bytree": [.6, .8, 1.0]}
    return {
        "Logistic Regression": (scaled(LogisticRegression(max_iter=1000)), {"logisticregression__C": [.001, .01, .1, 1, 10]}, 5),
        "Naive Bayes": (GaussianNB(), {"var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3]}, 4),
        "K-Nearest Neighbours": (scaled(KNeighborsClassifier(n_jobs=threads)), {"kneighborsclassifier__n_neighbors": [25, 51, 101, 201]}, 4),
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED), {"max_depth": [4, 5, 6, 7, 8, 10], "min_samples_leaf": [20, 50, 100, 200]}, 15),
        "SVM (RBF approx.)": (CalibratedClassifierCV(scaled(make_pipeline(Nystroem(random_state=SEED, n_components=200), LinearSVC(dual=False))), cv=3),
                              {"estimator__pipeline__nystroem__gamma": [.01, .03, .1], "estimator__pipeline__linearsvc__C": [.1, 1]}, 6),
        "Random Forest": (RandomForestClassifier(300, random_state=SEED, n_jobs=threads),
                          {"max_depth": [8, 10, 12, 16], "min_samples_leaf": [5, 10, 25, 50], "max_features": [.3, .5, "sqrt"]}, 8),
        "Neural Network (MLP)": (scaled(MLPClassifier(early_stopping=True, random_state=SEED, max_iter=60, batch_size=512)),
                                 {"mlpclassifier__hidden_layer_sizes": [(32,), (64, 32), (128, 64)], "mlpclassifier__alpha": [1e-4, 1e-2, .1],
                                  "mlpclassifier__learning_rate_init": [1e-3, 3e-3]}, 6),
        "LightGBM": (LGBMClassifier(random_state=SEED, n_jobs=threads, verbose=-1, subsample_freq=1),
                     {**boost, "num_leaves": [15, 31, 63], "min_child_samples": [20, 50, 100]}, 20),
        "CatBoost": (CatBoostClassifier(random_seed=SEED, thread_count=threads, verbose=0, allow_writing_files=False),
                     {"iterations": [300, 500], "depth": [4, 6, 7], "learning_rate": [.03, .05, .1], "l2_leaf_reg": [1, 3, 10]}, 8),
        "XGBoost": (xgb.XGBClassifier(random_state=SEED, n_jobs=threads, tree_method="hist"),
                    {**boost, "max_depth": [3, 4, 5, 6, 7], "min_child_weight": [1, 3, 5, 7], "gamma": [0, .1, .3, .5]}, 20),
        "Explainable Boosting (EBM)": (ExplainableBoostingClassifier(random_state=SEED, n_jobs=threads, outer_bags=8), None, 1),
        "XGBoost, consistent": (None, None, 1),  # reuses XGBoost's tuned settings; see run_model
    }


KEEP_FITTED = {"Logistic Regression", "XGBoost", "XGBoost, consistent", "Explainable Boosting (EBM)"}
slug = lambda name: "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")


def consistent_xgb(params, threads):
    return xgb.XGBClassifier(**params, random_state=SEED, n_jobs=threads, tree_method="hist",
                             monotone_constraints=tuple(CONSTRAINTS.values()))


def run_model(name, data, cache, threads, quick):
    path = cache / f"model_{slug(name)}.pkl"
    if path.exists():
        print(f"  {name}: cached"); return
    Xtr, Xte, ytr, yte, _ = data
    est, space, n_iter = model_zoo(threads)[name]
    t0 = time.time()
    if name == "XGBoost, consistent":
        base = cache / "model_xgboost.pkl"
        if not base.exists():
            run_model("XGBoost", data, cache, threads, quick)
        params = joblib.load(base)["params"]
        est = consistent_xgb(params, threads)
    elif space:
        search = RandomizedSearchCV(est, space, n_iter=2 if quick else n_iter, scoring="roc_auc", random_state=SEED, refit=False,
                                    cv=StratifiedKFold(3, shuffle=True, random_state=SEED))
        search.fit(Xtr, ytr)
        params = search.best_params_
        est = clone(est).set_params(**params)
    else:
        params = {}
    tune_s = time.time() - t0
    # Out-of-fold predictions on new folds: CV scores, and the only source for thresholds.
    oof, folds = np.zeros(len(ytr)), []
    for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(Xtr, ytr):
        oof[b] = clone(est).fit(Xtr.iloc[a], ytr.iloc[a]).predict_proba(Xtr.iloc[b])[:, 1]
        folds.append(roc_auc_score(ytr.iloc[b], oof[b]))
    t1 = time.time(); est.fit(Xtr, ytr); fit_s = time.time() - t1
    t2 = time.time(); p = est.predict_proba(Xte)[:, 1]; pred_ms = (time.time() - t2) / len(Xte) * 1e6
    joblib.dump({"name": name, "params": params, "cv": folds, "oof": oof, "test": p, "fit_s": fit_s,
                 "pred_us": pred_ms, "tune_s": tune_s, "model": est if name in KEEP_FITTED else None}, path)
    print(f"  {name}: CV AUC {np.mean(folds):.4f}, test AUC {roc_auc_score(yte, p):.4f}, {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- statistics
def delong(y, preds):
    """AUCs and their covariance for one or more prediction vectors on the same patients."""
    y = np.asarray(y); pos, neg = np.asarray(preds)[:, y == 1], np.asarray(preds)[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    r = lambda a: np.apply_along_axis(rankdata, 1, a)
    tx, ty, tz = r(pos), r(neg), r(np.hstack([pos, neg]))
    aucs = tz[:, :m].sum(1) / m / n - (m + 1) / 2 / n
    v01, v10 = (tz[:, :m] - tx) / n, 1 - (tz[:, m:] - ty) / m
    return aucs, np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n


def auc_ci(y, p):
    a, c = delong(y, [p]); s = 1.96 * np.sqrt(c[0, 0])
    return a[0], a[0] - s, a[0] + s


def auc_diff(y, p1, p2):
    a, c = delong(y, [p1, p2]); se = np.sqrt(max(c[0, 0] + c[1, 1] - 2 * c[0, 1], 1e-18)); d = a[0] - a[1]
    return d, d - 1.96 * se, d + 1.96 * se, 2 * norm.sf(abs(d) / se)


def holm(ps):
    order, out, worst = np.argsort(ps), np.empty(len(ps)), 0
    for k, i in enumerate(order):
        worst = max(worst, min(1, ps[i] * (len(ps) - k))); out[i] = worst
    return out


def ece(y, p, bins=10):
    q = pd.qcut(p, bins, duplicates="drop"); g = pd.DataFrame({"y": np.asarray(y), "p": p}).groupby(q, observed=True)
    return float((g.size() / len(p) * (g.y.mean() - g.p.mean()).abs()).sum())


def best_f1_threshold(y, p):
    pr, rc, t = precision_recall_curve(y, p)
    return float(t[np.argmax((2 * pr * rc / (pr + rc + 1e-12))[:-1])])


def at_threshold(y, p, t):
    h = (p >= t).astype(int); tn, fp, fn, tp = confusion_matrix(y, h).ravel()
    return {"Threshold": t, "Accuracy": (tp + tn) / len(h), "Sensitivity": tp / (tp + fn), "Specificity": tn / (tn + fp),
            "Precision": precision_score(y, h), "F1": f1_score(y, h), "MCC": matthews_corrcoef(y, h),
            "TP": tp, "FP": fp, "TN": tn, "FN": fn}


def pval(p):
    return "<0.001" if p < .001 else f"{p:.3f}"


def export_app_model(cal, threshold, folder):
    """Save a sigmoid-calibrated XGBoost for the app in XGBoost's portable format.

    Pickle is avoided on purpose: a model pickled on Colab (Linux) could not be opened on Windows.
    """
    folder.mkdir(parents=True, exist_ok=True)
    boosters = [c.estimator.get_booster() for c in cal.calibrated_classifiers_]
    for i, b in enumerate(boosters):
        b.save_model(folder / f"fold_{i}.ubj")
    trees = pd.concat([b.trees_to_dataframe() for b in boosters])
    splits = trees[trees.Feature != "Leaf"].groupby("Feature").Split
    lo, hi = splits.min(), splits.max()
    meta = {"features": FEATURES, "threshold": float(threshold),
            "calibration": [[float(c.calibrators[0].a_), float(c.calibrators[0].b_)] for c in cal.calibrated_classifiers_],
            "learned_range": {f: [int(np.ceil(lo[f])), int(np.floor(hi[f]))] for f in ("age_years", "height", "weight", "ap_hi", "ap_lo")}}
    (folder / "model.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- medical consistency
def worsened(X):
    """(label, patients it applies to, same patients with one factor made worse). Derived features are recomputed."""
    def change(mask, **kw):
        a = X[mask].copy(); b = a.copy()
        for k, f in kw.items():
            b[k] = f(b[k])
        b["bmi"] = b.weight / (b.height / 100) ** 2; b["pulse_pressure"] = b.ap_hi - b.ap_lo
        return a, b
    yield "Systolic BP +10 mmHg", *change(X.ap_hi <= 200, ap_hi=lambda s: s + 10)
    yield "Age +5 years", *change(X.age_years <= 60, age_years=lambda s: s + 5)
    yield "Weight +5 kg", *change(X.weight <= 110, weight=lambda s: s + 5)
    yield "Cholesterol normal to well above", *change(X.cholesterol == 1, cholesterol=lambda s: s * 0 + 3)
    yield "Glucose normal to well above", *change(X.gluc == 1, gluc=lambda s: s * 0 + 3)
    yield "Starts smoking", *change(X.smoke == 0, smoke=lambda s: s * 0 + 1)
    yield "Starts drinking alcohol", *change(X.alco == 0, alco=lambda s: s * 0 + 1)
    yield "Stops physical activity", *change(X.active == 1, active=lambda s: s * 0)


# ---------------------------------------------------------------- explainability
def run_xai(data, cache, threads, quick):
    path = cache / "xai.pkl"
    if path.exists():
        print("  xai: cached"); return
    import shap
    from lime.lime_tabular import LimeTabularExplainer
    Xtr, Xte, ytr, yte, _ = data
    saved = {n: joblib.load(cache / f"model_{slug(n)}.pkl") for n in ("XGBoost", "XGBoost, consistent", "Explainable Boosting (EBM)")}
    model = saved["XGBoost"]["model"]; booster = model.get_booster()
    # Every method explains the same number: the model's log-odds output.
    f = lambda A: booster.inplace_predict(np.asarray(A, dtype=np.float32), predict_type="margin", validate_features=False)
    rng = np.random.default_rng(SEED)
    n = 20 if quick else 300
    S = Xte.iloc[rng.choice(len(Xte), n, replace=False)].to_numpy()
    bg = Xtr.iloc[rng.choice(len(Xtr), 100, replace=False)].to_numpy()
    bg2 = Xtr.iloc[rng.choice(len(Xtr), 100, replace=False)].to_numpy()
    idx = {c: i for i, c in enumerate(FEATURES)}

    tree = shap.TreeExplainer(model)
    def tree_shap(A, seed=0): return np.asarray(tree.shap_values(pd.DataFrame(A, columns=FEATURES)))
    def kernel_shap(A, seed=0):
        np.random.seed(seed)
        ex = shap.KernelExplainer(f, (bg if seed == 0 else bg2)[:50])
        return np.asarray(ex.shap_values(A, silent=True, l1_reg=0))
    cats = [idx[c] for c in ("gender", "cholesterol", "gluc", "smoke", "alco", "active")]
    train_np = Xtr.to_numpy()
    def lime(A, seed=0):
        ex = LimeTabularExplainer(train_np, feature_names=FEATURES, categorical_features=cats, mode="regression", random_state=seed)
        out = np.zeros_like(A)
        for r, x in enumerate(A):
            for j, w in ex.explain_instance(x, f, num_features=len(FEATURES), num_samples=5000).as_map()[1]:
                out[r, j] = w
        return out
    def replace_mean(A, masks):
        """Mean output when the masked features are replaced by values from background patients."""
        big = np.repeat(A[:, None, :], len(bg), 1); m = masks[:, None, :]
        return f(np.where(m, bg[None], big).reshape(-1, A.shape[1])).reshape(len(A), -1).mean(1)
    def occlusion(A, seed=0):
        base = f(A)
        return np.column_stack([base - replace_mean(A, np.tile(np.arange(A.shape[1]) == j, (len(A), 1))) for j in range(A.shape[1])])

    # A slightly different measurement of the same patient: should give nearly the same explanation.
    N = S.copy()
    for c, sd in (("age_years", .2), ("height", .5), ("weight", .5), ("ap_hi", 1.5), ("ap_lo", 1.0)):
        N[:, idx[c]] += rng.normal(0, sd, n)
    N[:, idx["bmi"]] = N[:, idx["weight"]] / (N[:, idx["height"]] / 100) ** 2
    N[:, idx["pulse_pressure"]] = N[:, idx["ap_hi"]] - N[:, idx["ap_lo"]]

    base = f(S)
    single = occlusion(S)
    def curve(attr):
        order = np.argsort(-np.abs(attr), 1); out = [np.zeros(n)]
        for k in range(1, len(FEATURES) + 1):
            m = np.zeros(S.shape, bool); np.put_along_axis(m, order[:, :k], True, 1)
            out.append(np.abs(base - replace_mean(S, m)))
        return np.array(out)
    rank_corr = lambda A, B: float(np.nanmean([spearmanr(np.abs(a), np.abs(b))[0] for a, b in zip(A, B)]))

    methods, local = {}, {"TreeSHAP": tree_shap, "KernelSHAP": kernel_shap, "LIME": lime, "Occlusion": occlusion}
    for name, fn in local.items():
        t = time.time(); A = fn(S); sec = time.time() - t
        c = curve(A)
        methods[name] = {"attr": A, "ms": sec / n * 1000, "curve": c.mean(1),
                         "rerun": rank_corr(A, fn(S, seed=1)), "noise": rank_corr(A, fn(N)),
                         "faith": float(np.nanmean([np.corrcoef(a, b)[0, 1] for a, b in zip(A, single)])) if name != "Occlusion" else np.nan}
        print(f"  {name}: {sec / n * 1000:.1f} ms per patient", flush=True)
    rand = np.mean([curve(rng.random(S.shape)).mean(1) for _ in range(5)], 0)

    # Global importance: share of total importance given to each feature by each method.
    shap_test = tree_shap(Xte.to_numpy())
    con = saved["XGBoost, consistent"]
    shap_con = np.asarray(shap.TreeExplainer(con["model"]).shap_values(Xte))
    sub = rng.choice(len(Xte), min(len(Xte), 1000 if quick else 6000), replace=False)
    perm = permutation_importance(model, Xte.iloc[sub], yte.iloc[sub], scoring="roc_auc", n_repeats=5, random_state=SEED)
    gain = booster.get_score(importance_type="total_gain")
    ebm = saved["Explainable Boosting (EBM)"]["model"]
    ebm_imp = dict(zip(ebm.term_names_, ebm.term_importances()))
    glob = pd.DataFrame({
        "TreeSHAP": np.abs(shap_test).mean(0), "KernelSHAP": np.abs(methods["KernelSHAP"]["attr"]).mean(0),
        "LIME": np.abs(methods["LIME"]["attr"]).mean(0), "Occlusion": np.abs(methods["Occlusion"]["attr"]).mean(0),
        "Permutation": np.clip(perm.importances_mean, 0, None), "XGBoost gain": [gain.get(c, 0) for c in FEATURES],
        "EBM (own model)": [ebm_imp.get(c, 0) for c in FEATURES]}, index=FEATURES)
    joblib.dump({"sample": S, "methods": methods, "random_curve": rand, "global": glob / glob.sum(),
                 "shap_test": shap_test, "shap_con": shap_con}, path)


# ---------------------------------------------------------------- figures
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True, "legend.frameon": False,
                         "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 110,
                         "lines.linewidth": 2, "pdf.fonttype": 42})


def heat(ax, df, fmt="{:.2f}", vmin=0, vmax=1):
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
    ax.imshow(df.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto"); ax.grid(False)
    ax.set_xticks(range(df.shape[1]), df.columns, rotation=30, ha="right"); ax.set_yticks(range(df.shape[0]), df.index)
    ax.tick_params(length=0, colors=INK)
    for s in ax.spines.values(): s.set_visible(False)
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            v = df.values[i, j]
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8, color="white" if v > vmin + .6 * (vmax - vmin) else INK)


# ---------------------------------------------------------------- report
def report(data, out, cache, threads):
    Xtr, Xte, ytr, yte, counts = data
    style()
    R = {}
    for name in model_zoo(threads):
        p = cache / f"model_{slug(name)}.pkl"
        if p.exists():
            R[name] = joblib.load(p)
    md = ["# Results", "", "Generated by `cvd_experiments.py`. Every number comes from the run recorded in `run_info.json`.", ""]
    (out / "tables").mkdir(exist_ok=True); (out / "figures").mkdir(exist_ok=True)

    def table(key, caption, df, digits=3):
        df.to_csv(out / "tables" / f"{key}.csv", index=False)
        show = df.map(lambda v: v if isinstance(v, str) else "" if v is None or (isinstance(v, float) and np.isnan(v))
                      else f"{v:,}" if isinstance(v, (int, np.integer)) else f"{v:.{digits}f}")
        esc = lambda s: str(s).replace("%", r"\%").replace("&", r"\&").replace("_", r"\_").replace("<", r"$<$")
        tex = [r"\begin{table}[ht]", r"\centering", rf"\caption{{{esc(caption)}}}", rf"\label{{tab:{key}}}", r"\resizebox{\linewidth}{!}{%",
               r"\begin{tabular}{l" + "r" * (df.shape[1] - 1) + "}", r"\hline", " & ".join(map(esc, df.columns)) + r" \\", r"\hline"]
        tex += [" & ".join(map(esc, r)) + r" \\" for r in show.values] + [r"\hline", r"\end{tabular}}", r"\end{table}"]
        (out / "tables" / f"{key}.tex").write_text("\n".join(tex), encoding="utf-8")
        md.extend([f"## {caption}", "", "| " + " | ".join(df.columns) + " |", "|" + "---|" * df.shape[1],
                   *("| " + " | ".join(map(str, r)) + " |" for r in show.values), ""])

    def figure(key, caption, fig):
        for ext in ("png", "pdf"):
            fig.savefig(out / "figures" / f"{key}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig); md.extend([f"![{caption}](figures/{key}.png)", "", f"*{caption}*", ""])

    # --- data
    train_rows = set(map(tuple, Xtr.assign(y=ytr).to_numpy()))
    dup = np.array([tuple(r) in train_rows for r in Xte.assign(y=yte).to_numpy()])
    table("t1_data", "Dataset preparation", pd.DataFrame({"Step": list(counts), "Records": list(counts.values())}))
    both = pd.concat([Xtr.assign(y=ytr), Xte.assign(y=yte)])
    rows = [("Records", *[f"{int((both.y == k).sum()):,}" for k in (0, 1)])]
    for c in ("age_years", "bmi", "ap_hi", "ap_lo"):
        rows.append((NICE[c] + ", mean (SD)", *[f"{both[both.y == k][c].mean():.1f} ({both[both.y == k][c].std():.1f})" for k in (0, 1)]))
    for lab, c, v in (("Male", "gender", 2), ("Cholesterol well above normal", "cholesterol", 3), ("Glucose well above normal", "gluc", 3),
                      ("Smokers", "smoke", 1), ("Drink alcohol", "alco", 1), ("Physically active", "active", 1)):
        rows.append((lab, *[f"{(both[both.y == k][c] == v).mean():.1%}" for k in (0, 1)]))
    table("t2_cohort", "Patient characteristics", pd.DataFrame(rows, columns=["Characteristic", "No CVD", "CVD"]))

    # --- model comparison
    perf, half, chosen = [], [], []
    for name, r in R.items():
        a, lo, hi = auc_ci(yte, r["test"])
        perf.append({"Model": name, "CV AUC": f"{np.mean(r['cv']):.4f} ± {np.std(r['cv'], ddof=1):.4f}", "Test AUC": a, "95% CI": f"{lo:.3f} to {hi:.3f}",
                     "PR-AUC": average_precision_score(yte, r["test"]), "Brier": brier_score_loss(yte, r["test"]), "ECE": ece(yte, r["test"]),
                     "Log loss": log_loss(yte, r["test"]), "Fit time (s)": r["fit_s"], "_lo": lo, "_hi": hi})
        half.append({"Model": name, **at_threshold(yte, r["test"], .5)})
        chosen.append({"Model": name, **at_threshold(yte, r["test"], best_f1_threshold(ytr, r["oof"]))})
    perf = pd.DataFrame(perf).sort_values("Test AUC", ascending=False)
    order = perf.Model.tolist()
    table("t3_models", "Model comparison on the held-out test set", perf.drop(columns=["_lo", "_hi"]), 4)
    by = lambda rows: pd.DataFrame(rows).set_index("Model").loc[order].reset_index()
    table("t4_threshold_050", "Classification results at a threshold of 0.50", by(half))
    table("t5_threshold_f1", "Classification results at the F1-optimal threshold, chosen on training folds only", by(chosen))
    ref = "XGBoost"
    if ref in R:
        others = [m for m in order if m != ref]; d = [auc_diff(yte, R[ref]["test"], R[m]["test"]) for m in others]; adj = holm([x[3] for x in d])
        table("t6_delong", f"AUC difference between {ref} and each other model (DeLong test, Holm-corrected)", pd.DataFrame(
            [{"Compared with": m, "AUC difference": x[0], "95% CI": f"{x[1]:.4f} to {x[2]:.4f}", "p": pval(x[3]), "Corrected p": pval(q)} for m, x, q in zip(others, d, adj)]), 4)
    table("t7_settings", "Selected hyperparameters", pd.DataFrame([{"Model": m, "Settings": ", ".join(f"{k.split('__')[-1]}={v}" for k, v in R[m]["params"].items()) or "library defaults"} for m in order]))

    fig, ax = plt.subplots(figsize=(6.4, .32 * len(perf) + 1)); yy = np.arange(len(perf))[::-1]
    ax.hlines(yy, perf._lo, perf._hi, color=C[0], lw=2); ax.plot(perf["Test AUC"], yy, "o", color=C[0], ms=7, mec="white", mew=1.5)
    for v, h, k in zip(perf["Test AUC"], perf._hi, yy): ax.text(h + .001, k, f"{v:.3f}", va="center", fontsize=8)
    ax.set_yticks(yy, perf.Model); ax.tick_params(axis="y", length=0, colors=INK); ax.grid(axis="y", visible=False); ax.set_xlabel("Test AUC with 95% confidence interval")
    ax.margins(x=.09)
    figure("f1_auc_comparison", "Test AUC of every model with 95% confidence intervals", fig)

    pick = [m for m in ("Logistic Regression", "XGBoost", "XGBoost, consistent", "Explainable Boosting (EBM)") if m in R]
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.7))
    for m, c, ls in zip(pick, C, ("-", "-", "--", ":")):
        p = R[m]["test"]; fpr, tpr, _ = roc_curve(yte, p); axs[0].plot(fpr, tpr, color=c, ls=ls, label=f"{m} ({roc_auc_score(yte, p):.3f})")
        g = pd.DataFrame({"p": p, "y": yte.to_numpy()}).groupby(pd.qcut(p, 10, duplicates="drop"), observed=True).mean(); axs[1].plot(g.p, g.y, color=c, ls=ls, marker="o", ms=4)
        t = np.linspace(.05, .9, 60); y1 = yte.to_numpy() == 1
        axs[2].plot(t, [((p >= k) & y1).mean() - ((p >= k) & ~y1).mean() * k / (1 - k) for k in t], color=c, ls=ls)
    axs[0].plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (6, 4))); axs[0].set(title="ROC curve", xlabel="1 − specificity", ylabel="Sensitivity"); axs[0].legend(fontsize=7.5, loc="lower right")
    axs[1].plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (6, 4))); axs[1].set(title="Calibration", xlabel="Predicted probability", ylabel="Observed proportion")
    prev = yte.mean(); axs[2].plot(t, prev - (1 - prev) * t / (1 - t), color=MUTED, lw=1, ls=(0, (6, 4))); axs[2].text(.3, .02, "Treat all", fontsize=8, color=MUTED, ha="right"); axs[2].axhline(0, color=MUTED, lw=1)
    axs[2].set(title="Decision curve", xlabel="Threshold probability", ylabel="Net benefit", ylim=(-.03, .52)); fig.tight_layout()
    figure("f2_roc_calibration_decision", "Discrimination, calibration and clinical net benefit of the main models", fig)

    if "XGBoost" in R and "XGBoost, consistent" in R:
        x, c = R["XGBoost"], R["XGBoost, consistent"]
        # --- effect of calibration
        rows = []
        for m in ("XGBoost", "XGBoost, consistent"):
            est = R[m]["model"]
            rows.append({"Model": m, "Calibration": "None", "p": R[m]["test"]})
            for method in ("sigmoid", "isotonic"):
                cal = CalibratedClassifierCV(clone(est), method=method, cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).fit(Xtr, ytr)
                rows.append({"Model": m, "Calibration": method.capitalize(), "p": cal.predict_proba(Xte)[:, 1]})
                if m == "XGBoost, consistent" and method == "sigmoid":
                    oof = cross_val_predict(cal, Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=7), method="predict_proba")[:, 1]
                    export_app_model(cal, best_f1_threshold(ytr, oof), out / "app_model")
        table("t8_calibration", "Effect of probability calibration on the test set", pd.DataFrame([{**{k: r[k] for k in ("Model", "Calibration")}, "AUC": roc_auc_score(yte, r["p"]),
              "Brier": brier_score_loss(yte, r["p"]), "ECE": ece(yte, r["p"]), "Lowest score": r["p"].min(), "Highest score": r["p"].max()} for r in rows]), 4)

        # --- medical consistency
        rows = []
        for lab, a, b in worsened(Xte):
            row = {"Change made to the patient": lab, "Patients": len(a)}
            for tag, m in (("Standard", x), ("Consistent", c)):
                d = m["model"].predict_proba(b)[:, 1] - m["model"].predict_proba(a)[:, 1]
                row[f"{tag}: wrong direction (%)"] = float((d < -1e-6).mean() * 100); row[f"{tag}: mean change (points)"] = float(d.mean() * 100)
            rows.append(row)
        cons = pd.DataFrame(rows)
        table("t9_consistency", "How often predicted risk falls when a risk factor is made worse", cons, 1)
        rows = []
        for lab, p in (("Standard XGBoost", x["test"]), ("XGBoost with medical rules", c["test"])):
            a, lo, hi = auc_ci(yte, p); d = auc_diff(yte, p, x["test"])
            rows.append({"Model": lab, "Test AUC": a, "95% CI": f"{lo:.4f} to {hi:.4f}", "Change vs standard": d[0], "p": "" if p is x["test"] else pval(d[3]), "Brier": brier_score_loss(yte, p)})
        table("t10_cost_of_rules", "Cost of adding medical rules", pd.DataFrame(rows), 4)
        fig, ax = plt.subplots(figsize=(6.8, 3.6)); yy = np.arange(len(cons))[::-1]; s, k = cons.iloc[:, 2], cons.iloc[:, 4]
        ax.hlines(yy, k, s, color="#b9c0c2", lw=2); ax.plot(s, yy, "o", color=C[1], ms=8, label="Standard XGBoost"); ax.plot(k, yy, "o", color=C[0], ms=8, label="With medical rules")
        for v, q in zip(s, yy): ax.text(v + 2, q, f"{v:.0f}%", va="center", fontsize=8)
        ax.set_yticks(yy, cons.iloc[:, 0]); ax.tick_params(axis="y", length=0, colors=INK); ax.grid(axis="y", visible=False); ax.set_xlim(-3, 108)
        ax.set_xlabel("Patients whose predicted risk falls when the factor worsens (%)"); ax.legend(loc="lower center", bbox_to_anchor=(.4, 1), ncol=2)
        figure("f3_medical_consistency", "Medically wrong responses, before and after adding medical rules", fig)

        fig, axs = plt.subplots(1, 4, figsize=(11.5, 2.9), sharey=True); samp = Xte.sample(2000, random_state=SEED)
        for ax, (feat, grid) in zip(axs, (("ap_hi", np.arange(95, 186, 5)), ("age_years", np.arange(40, 65, 1.)), ("gluc", [1, 2, 3]), ("smoke", [0, 1]))):
            for m, col, lab, ls in ((x, C[1], "Standard XGBoost", "-"), (c, C[0], "With medical rules", "--")):
                v = []
                for g in grid:
                    q = samp.copy(); q[feat] = g; q["pulse_pressure"] = q.ap_hi - q.ap_lo; v.append(m["model"].predict_proba(q)[:, 1].mean())
                ax.plot(grid, v, color=col, ls=ls, label=lab, marker="o" if len(grid) < 4 else None)
            ax.set_xlabel(NICE[feat] + {"ap_hi": " (mmHg)", "age_years": " (years)", "gluc": " level", "smoke": " (0 no, 1 yes)"}[feat])
            if len(grid) < 4: ax.set_xticks(grid)
        axs[0].set_ylabel("Mean predicted probability"); axs[0].legend(fontsize=8); fig.tight_layout()
        figure("f4_response_curves", "Average model response to four factors", fig)

        # --- why smoking looks protective
        z = StandardScaler().fit(Xtr); rows = []
        for feat in ("smoke", "alco", "gluc"):
            top = both[feat].max(); a, b = both[both[feat] == both[feat].min()].y.mean(), both[both[feat] == top].y.mean()
            only = LogisticRegression(C=1e6, max_iter=1000).fit(Xtr[[feat]], ytr).coef_[0, 0]
            full = LogisticRegression(C=1e6, max_iter=2000).fit(z.transform(Xtr), ytr).coef_[0, FEATURES.index(feat)] / z.scale_[FEATURES.index(feat)]
            rows.append({"Factor": NICE[feat], "CVD rate, lowest level (%)": a * 100, "CVD rate, highest level (%)": b * 100, "Odds ratio, alone": np.exp(only), "Odds ratio, adjusted": np.exp(full)})
        table("t11_data_paradox", "The unexpected directions come from the data, not from XGBoost", pd.DataFrame(rows), 2)

        # --- subgroups
        rows = []; groups = [("All", np.ones(len(Xte), bool)), ("Female", Xte.gender == 1), ("Male", Xte.gender == 2), ("Age under 45", Xte.age_years < 45),
                             ("Age 45 to 54.9", Xte.age_years.between(45, 54.99)), ("Age 55 and over", Xte.age_years >= 55)]
        for lab, m in groups:
            m = np.asarray(m); row = {"Group": lab, "Patients": int(m.sum()), "CVD rate": yte[m].mean()}
            for tag, r in (("Standard", x), ("Consistent", c)):
                a, lo, hi = auc_ci(yte[m], r["test"][m]); row[f"{tag} AUC (95% CI)"] = f"{a:.3f} ({lo:.3f} to {hi:.3f})"; row[f"{tag} ECE"] = ece(yte[m], r["test"][m])
            rows.append(row)
        table("t12_subgroups", "Performance by sex and age group", pd.DataFrame(rows))
        rows = []; med = Xtr.age_years.median()
        for lab, a_tr, a_te, b_tr, b_te in (("Younger half, then older half", Xtr.age_years < med, Xte.age_years < med, Xtr.age_years >= med, Xte.age_years >= med),
                                           ("Older half, then younger half", Xtr.age_years >= med, Xte.age_years >= med, Xtr.age_years < med, Xte.age_years < med),
                                           ("Men, then women", Xtr.gender == 2, Xte.gender == 2, Xtr.gender == 1, Xte.gender == 1),
                                           ("Women, then men", Xtr.gender == 1, Xte.gender == 1, Xtr.gender == 2, Xte.gender == 2)):
            m1, m2 = clone(x["model"]).fit(Xtr[a_tr], ytr[a_tr]), clone(x["model"]).fit(Xtr[b_tr], ytr[b_tr]); s = lambda m, k: roc_auc_score(yte[k], m.predict_proba(Xte[k])[:, 1])
            rows.append({"Trained on, then tested on": lab, "AUC, unseen patients of same group": s(m1, a_te), "AUC, other group": s(m1, b_te), "AUC, other group if trained on it": s(m2, b_te)})
        table("t13_transfer", "Transfer between patient groups, tested on held-out patients", pd.DataFrame(rows))
        info_dup = {"test_rows_identical_to_a_training_row": int(dup.sum()), "xgboost_auc_without_them": float(roc_auc_score(yte[~dup], x["test"][~dup]))}
    else:
        info_dup = {}

    # --- explainability
    if (cache / "xai.pkl").exists():
        Q = joblib.load(cache / "xai.pkl"); M = Q["methods"]; names = list(M); n = len(Q["sample"])
        area = lambda cv: float(np.trapezoid(cv, dx=1) / (len(cv) - 1))
        table("t14_xai", f"Explanation methods compared on the same XGBoost model and {n} test patients", pd.DataFrame(
            [{"Method": m, "Faithfulness (removal area)": area(r["curve"]), "Agreement with single-feature effect": r["faith"], "Same result when rerun": r["rerun"],
              "Stability to small measurement noise": r["noise"], "Time per patient (ms)": r["ms"]} for m, r in M.items()]
            + [{"Method": "Random order (baseline)", "Faithfulness (removal area)": area(Q["random_curve"])}]))
        G = Q["global"]; G = G.loc[G["TreeSHAP"].sort_values(ascending=False).index]
        table("t15_global_importance", "Share of total importance given to each feature (%)", (G * 100).rename(index=NICE).rename_axis("Feature").reset_index(), 1)
        ag, top3, sign = (pd.DataFrame(1.0, names, names) for _ in range(3))
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                A, B = M[a]["attr"], M[b]["attr"]
                ag.loc[a, b] = ag.loc[b, a] = np.nanmean([spearmanr(np.abs(p), np.abs(q))[0] for p, q in zip(A, B)])
                t = lambda Z: np.argsort(-np.abs(Z), 1)[:, :3]
                top3.loc[a, b] = top3.loc[b, a] = np.mean([len(set(p) & set(q)) / 3 for p, q in zip(t(A), t(B))])
                hit = np.take_along_axis(np.sign(A) == np.sign(B), t(A), 1); sign.loc[a, b] = sign.loc[b, a] = hit.mean()
        table("t16_xai_agreement", "Agreement between explanation methods", pd.DataFrame([{"Methods": f"{a} and {b}", "Rank correlation": ag.loc[a, b], "Same top 3 features": top3.loc[a, b],
              "Same direction for top 3": sign.loc[a, b]} for i, a in enumerate(names) for b in names[i + 1:]]))
        rows = []; St = pd.DataFrame(Q["sample"], columns=FEATURES)
        for lab, feat, mask in (("Smoker", "smoke", lambda d: d.smoke == 1), ("Drinks alcohol", "alco", lambda d: d.alco == 1), ("Glucose well above normal", "gluc", lambda d: d.gluc == 3),
                                ("Cholesterol well above normal", "cholesterol", lambda d: d.cholesterol == 3), ("Inactive", "active", lambda d: d.active == 0), ("Systolic BP 140 or more", "ap_hi", lambda d: d.ap_hi >= 140)):
            j = FEATURES.index(feat); m = mask(Xte).to_numpy(); k = mask(St).to_numpy()
            rows.append({"Patients who are": lab, "n (test set)": int(m.sum()), "TreeSHAP, standard": (Q["shap_test"][m, j] < 0).mean() * 100, "TreeSHAP, consistent": (Q["shap_con"][m, j] < 0).mean() * 100,
                         "n (sample)": int(k.sum()), **{q: (M[q]["attr"][k, j] < 0).mean() * 100 for q in ("KernelSHAP", "LIME")}})
        table("t17_xai_direction", "Patients for whom a known risk factor is explained as lowering risk (%)", pd.DataFrame(rows), 1)

        fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.1), gridspec_kw={"width_ratios": [1.7, 1]})
        heat(axs[0], (G * 100).rename(index=NICE), "{:.0f}", 0, 60); axs[0].set_title("Share of importance by method (%)")
        heat(axs[1], ag); axs[1].set_title("Rank correlation between methods"); fig.tight_layout()
        figure("f5_xai_importance_agreement", "Feature importance and agreement across explanation methods", fig)
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw={"width_ratios": [1.4, 1]}); ks = range(len(FEATURES) + 1)
        for (m, r), col, ls in zip(M.items(), C, ("-", "--", "-", ":")): axs[0].plot(ks, r["curve"], color=col, ls=ls, label=m)
        axs[0].plot(ks, Q["random_curve"], color=MUTED, lw=1.5, ls=(0, (6, 4)), label="Random order"); axs[0].legend()
        axs[0].set(title="Faithfulness: higher and earlier is better", xlabel="Top-ranked features removed", ylabel="Change in model output (log-odds)")
        axs[1].barh(range(len(names))[::-1], [M[m]["ms"] for m in names], color=C[0], height=.5); axs[1].set_xscale("log"); axs[1].set_yticks(range(len(names))[::-1], names); axs[1].grid(axis="y", visible=False)
        for i, m in zip(range(len(names))[::-1], names): axs[1].text(M[m]["ms"] * 1.15, i, f"{M[m]['ms']:.{0 if M[m]['ms'] >= 10 else 1}f} ms", va="center", fontsize=8)
        axs[1].margins(x=.25); axs[1].tick_params(axis="y", length=0, colors=INK); axs[1].set(title="Time per patient (log scale)", xlabel="Milliseconds"); fig.tight_layout()
        figure("f6_xai_faithfulness_speed", "Faithfulness and speed of explanation methods", fig)
        import shap
        for key, lab, sv, X in (("f7_shap_standard", "SHAP summary of the standard XGBoost", Q["shap_test"], Xte), ("f8_shap_consistent", "SHAP summary of XGBoost with medical rules", Q["shap_con"], Xte)):
            shap.summary_plot(sv, X.rename(columns=NICE), show=False, plot_size=(7, 4.6), max_display=13, rng=np.random.default_rng(SEED)); fig = plt.gcf(); fig.axes[0].grid(False)
            fig.axes[0].set_xlabel("SHAP value (effect on log-odds of CVD)"); figure(key, lab, fig)

    import sklearn
    info = {"python": platform.python_version(), "xgboost": xgb.__version__, "scikit-learn": sklearn.__version__, "numpy": np.__version__, "seed": SEED, **info_dup}
    (out / "run_info.json").write_text(json.dumps(info, indent=2)); (out / "results.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Report written to {out}")


def main():
    names = list(model_zoo(1))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True); ap.add_argument("--out", default="results"); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--stage", choices=["all", "models", "xai", "report"], default="all")
    ap.add_argument("--models", help="comma-separated part of the model names, to run only some of them")
    ap.add_argument("--quick", action="store_true", help="tiny run on 4,000 rows to check that everything works; not for results")
    a = ap.parse_args(); out = Path(a.out); cache = out / "cache"; cache.mkdir(parents=True, exist_ok=True)
    data = load(a.data)
    if a.quick:
        Xtr, Xte, ytr, yte, cnt = data; data = (Xtr[:4000], Xte[:2000], ytr[:4000], yte[:2000], cnt)
    if a.stage in ("all", "models"):
        for n in names:
            if not a.models or any(s.strip().lower() in n.lower() for s in a.models.split(",")):
                run_model(n, data, cache, a.threads, a.quick)
    if a.stage in ("all", "xai"):
        run_xai(data, cache, a.threads, a.quick)
    if a.stage in ("all", "report"):
        report(data, out, cache, a.threads)


if __name__ == "__main__":
    main()
