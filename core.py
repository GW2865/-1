# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neighbors import NearestNeighbors


@dataclass
class TrainArtifacts:
    model: Pipeline
    feat_cols: List[str]
    cat_cols: List[str]
    num_cols: List[str]
    metrics: Dict[str, float]
    scaler: StandardScaler
    knn_penalty: Optional[NearestNeighbors]
    positive_num_bounds: Dict[str, Tuple[float, float]]


# =========================
# Utils (adapted from your script)
# =========================
def infer_categorical_columns(X: pd.DataFrame):
    force_numeric = {
        "Raw material ratio", "CN ratio", "Moisture content",
        "Aeration rate (heating phase)", "Aeration rate (thermophilic phase)", "Aeration rate (cooling phase)",
        "Turning frequency", "Aeration duration", "Aeration interval", "Composting period",
        "T", "Tmax", "Tmin", "Total radiation", "Net radiation", "Wind speed", "Atmospheric pressure",
        "Precipitation"
    }

    cat_cols = []
    for c in X.columns:
        if c in force_numeric:
            continue
        if pd.api.types.is_object_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c]) or pd.api.types.is_categorical_dtype(X[c]):
            cat_cols.append(c)
        elif pd.api.types.is_integer_dtype(X[c]) and X[c].nunique(dropna=True) <= 30:
            cat_cols.append(c)

    num_cols = [c for c in X.columns if c not in cat_cols]
    return cat_cols, num_cols


def apply_fixed_params(df: pd.DataFrame, fixed_params: dict):
    out = df.copy()
    for k, v in fixed_params.items():
        if k in out.columns:
            out[k] = v
    return out


def quantile_bounds_num(X_df: pd.DataFrame, cols, q_low=0.01, q_high=0.99):
    b = {}
    for c in cols:
        v = pd.to_numeric(X_df[c], errors="coerce").to_numpy()
        if np.all(~np.isfinite(v)):
            raise ValueError(f"Numeric feature '{c}' is all NaN / non-finite; please check your data.")
        lo = float(np.nanquantile(v, q_low))
        hi = float(np.nanquantile(v, q_high))
        if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
            lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
        b[c] = (lo, hi)
    return b


def load_scenarios_excel_df(df: pd.DataFrame, feature_cols: List[str]):
    if "ScenarioID" not in df.columns:
        raise ValueError("Scenarios must contain column: ScenarioID")

    keep_cols = ["ScenarioID"] + [c for c in df.columns if c in feature_cols]
    df = df[keep_cols].copy()

    for c in feature_cols:
        if c not in df.columns:
            df[c] = np.nan

    df = df.dropna(subset=["ScenarioID"]).copy()
    df["ScenarioID"] = df["ScenarioID"].astype(str).str.strip()
    df = df[df["ScenarioID"] != ""].copy()
    return df


def filter_by_scenario(
    X: pd.DataFrame,
    scenario: dict,
    cat_cols: list,
    num_cols: list,
    num_tol: float = 0.15,
    min_rows: int = 200,
    knn_fallback_k: int = 800,
    preprocessor=None,
    scaler=None,
):
    mask = pd.Series(True, index=X.index)

    for c in cat_cols:
        if c in scenario and pd.notna(scenario[c]):
            mask &= (X[c].astype(str) == str(scenario[c]))

    for c in num_cols:
        if c in scenario and pd.notna(scenario[c]):
            v0 = pd.to_numeric(scenario[c], errors="coerce")
            if not np.isfinite(v0):
                continue
            col = pd.to_numeric(X[c], errors="coerce")
            if abs(v0) > 1e-12:
                lo, hi = float(v0 * (1 - num_tol)), float(v0 * (1 + num_tol))
            else:
                sd = float(np.nanstd(col))
                lo, hi = -num_tol * sd, num_tol * sd
            mask &= (col >= lo) & (col <= hi)

    X_sub = X.loc[mask].copy()

    if len(X_sub) < min_rows and (preprocessor is not None) and (scaler is not None):
        one = pd.DataFrame([{c: scenario.get(c, np.nan) for c in X.columns}])
        Z_all = preprocessor.transform(X)
        Z_all_s = scaler.transform(Z_all)
        Z_one = preprocessor.transform(one)
        Z_one_s = scaler.transform(Z_one)

        nn = NearestNeighbors(n_neighbors=min(knn_fallback_k, len(X)), metric="euclidean")
        nn.fit(Z_all_s)
        _, idx = nn.kneighbors(Z_one_s, return_distance=True)
        X_sub = X.iloc[idx[0]].copy()

    return X_sub


# =========================
# SHAP interval helpers
# =========================
def shap_positive_intervals(x, shap_v, n_bins: int = 20, min_count: int = 30):
    df_tmp = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"),
                           "s": pd.to_numeric(shap_v, errors="coerce")}).dropna()
    if len(df_tmp) < max(min_count, n_bins * 3):
        return []
    try:
        bins = pd.qcut(df_tmp["x"], q=n_bins, duplicates="drop")
    except ValueError:
        return []
    grp = df_tmp.groupby(bins, observed=True).agg(
        x_lo=("x", "min"),
        x_hi=("x", "max"),
        s_mean=("s", "mean"),
        cnt=("s", "size")
    ).reset_index(drop=True)
    grp.loc[grp["cnt"] < min_count, "s_mean"] = np.nan
    good = (grp["s_mean"] > 0) & grp["s_mean"].notna()

    intervals = []
    i = 0
    while i < len(grp):
        if not bool(good.iloc[i]):
            i += 1
            continue
        j = i
        support = 0
        lo = float(grp.loc[i, "x_lo"])
        hi = float(grp.loc[i, "x_hi"])
        while j < len(grp) and bool(good.iloc[j]):
            support += int(grp.loc[j, "cnt"])
            hi = float(grp.loc[j, "x_hi"])
            j += 1
        intervals.append((lo, hi, support))
        i = j
    intervals.sort(key=lambda t: t[2], reverse=True)
    return intervals


def _best_interval_from_bootstrap(x_s, s_s, n_bins=20, min_count=30):
    intervals = shap_positive_intervals(x_s, s_s, n_bins=n_bins, min_count=min_count)
    if not intervals:
        return None
    lo, hi, support = intervals[0]
    return float(lo), float(hi), int(support)


def bootstrap_stable_positive_interval(
    x, s, qlo: float, qhi: float, B: int = 30, grid_size: int = 200,
    prob_thresh: float = 0.6, n_bins: int = 20, min_count: int = 30, random_state: int = 42
):
    df_tmp = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"),
                           "s": pd.to_numeric(s, errors="coerce")}).dropna()
    if len(df_tmp) < max(min_count, n_bins * 3):
        return None

    rs = np.random.RandomState(random_state)
    n = len(df_tmp)
    grid = np.linspace(qlo, qhi, grid_size)

    cover = np.zeros_like(grid, dtype=float)
    valid = 0
    support_sum = 0

    x_arr = df_tmp["x"].values
    s_arr = df_tmp["s"].values

    for _ in range(B):
        idx = rs.randint(0, n, size=n)
        xb = pd.Series(x_arr[idx])
        sb = pd.Series(s_arr[idx])

        best = _best_interval_from_bootstrap(xb, sb, n_bins=n_bins, min_count=min_count)
        if best is None:
            continue

        lo, hi, support = best
        lo2, hi2 = max(lo, qlo), min(hi, qhi)
        if lo2 >= hi2:
            continue

        valid += 1
        support_sum += support
        cover += ((grid >= lo2) & (grid <= hi2)).astype(float)

    if valid == 0:
        return None

    prob = cover / valid
    good = prob >= prob_thresh

    best_seg = None
    i = 0
    while i < len(good):
        if not bool(good[i]):
            i += 1
            continue
        j = i
        while j < len(good) and bool(good[j]):
            j += 1
        seg_prob = float(prob[i:j].mean())
        seg_len = float(grid[j - 1] - grid[i])
        score = seg_len * seg_prob
        if best_seg is None or score > best_seg[2]:
            best_seg = (i, j, score)
        i = j

    if best_seg is None:
        return None

    i, j, _ = best_seg
    lo_final = float(grid[i])
    hi_final = float(grid[j - 1])
    stability = float(prob[i:j].mean())
    return lo_final, hi_final, stability, valid, support_sum


# =========================
# Training + SHAP bounds
# =========================
def train_model(
    df: pd.DataFrame,
    target: str = "GI",
    random_state: int = 42,
    n_estimators: int = 400,
    max_samples_for_shap: int = 5000,
    topk_num_for_interval: int = 12,
    boot_b: int = 30,
    prob_thresh: float = 0.6,
    grid_size: int = 200,
    use_penalty: bool = True,
    n_neighbors_penalty: int = 5,
    penalty_lambda: float = 0.2,
):
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found.")

    df = df.dropna(subset=[target]).copy()
    X = df.drop(columns=[target])
    y = pd.to_numeric(df[target], errors="coerce").astype(float)
    if y.isna().any():
        raise ValueError("Target contains NaN after coercion; please clean data.")
    y = y.values

    feat_cols = list(X.columns)
    cat_cols, num_cols = infer_categorical_columns(X)

    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    preprocess = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("ohe", ohe)]), cat_cols),
        ],
        remainder="drop"
    )

    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1
    )

    model = Pipeline([("pre", preprocess), ("rf", rf)])

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=random_state)
    model.fit(X_tr, y_tr)

    y_pred = model.predict(X_te)
    mse = mean_squared_error(y_te, y_pred)
    metrics = {
        "R2_test": float(r2_score(y_te, y_pred)),
        "RMSE_test":  float(np.sqrt(mse)),
    }

    # penalty space: IMPORTANT transform (not fit_transform)
    Xtr_trans = model.named_steps["pre"].transform(X_tr)
    scaler = StandardScaler()
    Xtr_scaled = scaler.fit_transform(Xtr_trans)

    knn_penalty = None
    if use_penalty:
        knn_penalty = NearestNeighbors(n_neighbors=n_neighbors_penalty, metric="euclidean")
        knn_penalty.fit(Xtr_scaled)

    # SHAP global positive bounds (numeric only)
    num_bounds_global = quantile_bounds_num(X, num_cols, q_low=0.01, q_high=0.99)
    if len(num_cols) == 0:
        positive_num_bounds = {}
        return TrainArtifacts(model, feat_cols, cat_cols, num_cols, metrics, scaler, knn_penalty, positive_num_bounds)

    X_shap_raw = X.sample(max_samples_for_shap, random_state=random_state) if len(X) > max_samples_for_shap else X.copy()
    pre = model.named_steps["pre"]
    rf_est = model.named_steps["rf"]
    num_imp = pre.named_transformers_["num"].named_steps["imp"]

    X_shap_num_imp = pd.DataFrame(
        num_imp.transform(X_shap_raw[num_cols]),
        columns=num_cols,
        index=X_shap_raw.index
    )
    X_shap_trans = pre.transform(X_shap_raw)

    explainer = shap.TreeExplainer(rf_est)
    try:
        sv = explainer(X_shap_trans)
        vals = np.asarray(sv.values)
    except Exception:
        shap_values_raw = explainer.shap_values(X_shap_trans)
        vals = np.asarray(getattr(shap_values_raw, "values", shap_values_raw))
    if vals.ndim == 3:
        vals = vals[:, :, 0]

    n_num = len(num_cols)
    shap_num = vals[:, :n_num]

    num_importance = np.abs(shap_num).mean(axis=0)
    num_importance_df = (pd.DataFrame({"Feature": num_cols, "MeanAbsShap": num_importance})
                         .sort_values("MeanAbsShap", ascending=False).reset_index(drop=True))

    top_num_feats = num_importance_df["Feature"].head(min(topk_num_for_interval, len(num_cols))).tolist()

    positive_num_bounds = {}
    min_count = max(30, int(0.02 * len(X_shap_num_imp)))

    for feat in top_num_feats:
        s_feat = pd.Series(shap_num[:, num_cols.index(feat)], index=X_shap_num_imp.index)
        x_feat = X_shap_num_imp[feat]
        qlo, qhi = num_bounds_global[feat]
        res = bootstrap_stable_positive_interval(
            x=x_feat, s=s_feat, qlo=qlo, qhi=qhi,
            B=boot_b, grid_size=grid_size, prob_thresh=prob_thresh,
            n_bins=20, min_count=min_count, random_state=random_state
        )
        if res is None:
            positive_num_bounds[feat] = (qlo, qhi)
        else:
            lo2, hi2, *_ = res
            if lo2 < hi2:
                positive_num_bounds[feat] = (lo2, hi2)
            else:
                positive_num_bounds[feat] = (qlo, qhi)

    return TrainArtifacts(model, feat_cols, cat_cols, num_cols, metrics, scaler, knn_penalty, positive_num_bounds)


# =========================
# GA scenario optimization
# =========================
def run_ga_for_scenarios(
    artifacts: TrainArtifacts,
    df: pd.DataFrame,
    scenarios_df: pd.DataFrame,
    target: str = "GI",
    scenario_num_tol: float = 0.15,
    scenario_min_rows: int = 200,
    scenario_knn_fallback_k: int = 800,
    use_penalty: bool = True,
    penalty_lambda: float = 0.2,
    ga_pop: int = 200,
    ga_gens: int = 60,
    tourn_size: int = 3,
    cx_rate: float = 0.9,
    mut_rate: float = 0.3,
    mut_scale: float = 0.15,
    elite_k: int = 5,
    random_state: int = 42,
    topn_per_scenario: int = 50,
):
    rng = np.random.RandomState(random_state)

    df = df.dropna(subset=[target]).copy()
    X = df.drop(columns=[target])

    feat_cols = artifacts.feat_cols
    cat_cols = artifacts.cat_cols
    num_cols = artifacts.num_cols

    model = artifacts.model
    scaler = artifacts.scaler
    knn_penalty = artifacts.knn_penalty
    positive_num_bounds = artifacts.positive_num_bounds

    all_best_rows = []
    all_top_rows = []

    for _, srow in scenarios_df.iterrows():
        scenario_id = str(srow["ScenarioID"]).strip()
        fixed_runtime = {c: srow[c] for c in feat_cols if pd.notna(srow.get(c, np.nan))}

        X_ctx = filter_by_scenario(
            X=X,
            scenario=fixed_runtime,
            cat_cols=cat_cols,
            num_cols=num_cols,
            num_tol=scenario_num_tol,
            min_rows=scenario_min_rows,
            knn_fallback_k=scenario_knn_fallback_k,
            preprocessor=model.named_steps["pre"],
            scaler=scaler,
        )

        # category pools
        cat_values = {c: sorted(pd.Series(X_ctx[c].dropna().unique()).tolist()) for c in cat_cols}
        for c in cat_cols:
            if len(cat_values[c]) == 0:
                cat_values[c] = sorted(pd.Series(X[c].dropna().unique()).tolist())

        # numeric bounds from context
        num_bounds_ctx = quantile_bounds_num(X_ctx, num_cols, q_low=0.05, q_high=0.95)
        final_num_bounds = dict(num_bounds_ctx)

        # intersect with SHAP positive bounds where possible
        for k, (lo, hi) in positive_num_bounds.items():
            if k in final_num_bounds:
                lo2, hi2 = final_num_bounds[k]
                new_lo, new_hi = max(lo2, lo), min(hi2, hi)
                if new_lo < new_hi:
                    final_num_bounds[k] = (new_lo, new_hi)

        tunable_feats = [c for c in feat_cols if c not in fixed_runtime]
        if len(tunable_feats) == 0:
            # all fixed: just evaluate
            one = pd.DataFrame([{c: fixed_runtime.get(c, np.nan) for c in feat_cols}])
            pred = float(model.predict(one)[0])
            best_row = one.iloc[0].copy()
            best_row["ScenarioID"] = scenario_id
            best_row["pred_GI"] = pred
            best_row["fitness"] = pred
            all_best_rows.append(best_row)
            all_top_rows.append(pd.DataFrame([best_row]))
            continue

        def random_individual():
            row = {}
            for c in feat_cols:
                if c in fixed_runtime:
                    row[c] = fixed_runtime[c]
                elif c in cat_cols:
                    row[c] = rng.choice(cat_values[c])
                else:
                    lo, hi = final_num_bounds[c]
                    row[c] = float(rng.uniform(lo, hi))
            return row

        def clip_numeric(df_pop: pd.DataFrame):
            out = df_pop.copy()
            for c in num_cols:
                lo, hi = final_num_bounds[c]
                out[c] = np.clip(pd.to_numeric(out[c], errors="coerce"), lo, hi)
            return out

        def fitness(df_pop: pd.DataFrame):
            df_pop = df_pop[feat_cols].copy()
            df_pop = apply_fixed_params(df_pop, fixed_runtime)
            df_pop = clip_numeric(df_pop)
            pred = model.predict(df_pop)

            if use_penalty and knn_penalty is not None:
                Z = model.named_steps["pre"].transform(df_pop)
                Zs = scaler.transform(Z)
                d, _ = knn_penalty.kneighbors(Zs, return_distance=True)
                return pred - penalty_lambda * d.mean(axis=1)

            return pred

        def tournament_select(pop_rows, fit_vals, k):
            sel = []
            n = len(pop_rows)
            for _ in range(k):
                idx = rng.choice(n, size=tourn_size, replace=False)
                best = idx[np.argmax(fit_vals[idx])]
                sel.append(pop_rows[best].copy())
            return sel

        def uniform_crossover(a, b):
            child1, child2 = a.copy(), b.copy()
            for c in tunable_feats:
                if rng.rand() < 0.5:
                    child1[c], child2[c] = child2[c], child1[c]
            return child1, child2

        def mutate(ind):
            for c in tunable_feats:
                if c in fixed_runtime:
                    continue
                if c in cat_cols:
                    if rng.rand() < 0.2:
                        pool = cat_values[c]
                        if len(pool) > 1:
                            cur = ind.get(c, pool[0])
                            cand = [v for v in pool if v != cur]
                            if cand:
                                ind[c] = rng.choice(cand)
                else:
                    lo, hi = final_num_bounds[c]
                    width = (hi - lo) * mut_scale
                    try:
                        ind[c] = float(ind[c]) + rng.normal(0.0, width)
                    except Exception:
                        ind[c] = float(rng.uniform(lo, hi))
                    ind[c] = float(np.clip(ind[c], lo, hi))
            return ind

        history = []

        def log_top(df_pop: pd.DataFrame, fit_vals: np.ndarray):
            base = df_pop[feat_cols].copy()
            pred = model.predict(base)
            out = base.copy()
            out["fitness"] = fit_vals
            out["pred_GI"] = pred
            if use_penalty and knn_penalty is not None:
                Z = model.named_steps["pre"].transform(base)
                Zs = scaler.transform(Z)
                d, _ = knn_penalty.kneighbors(Zs, return_distance=True)
                out["knn_dist"] = d.mean(axis=1)
            out = out.sort_values("fitness", ascending=False).head(20)
            history.append(out)

        pop = [random_individual() for _ in range(ga_pop)]
        df_pop = pd.DataFrame(pop)
        fit = fitness(df_pop)
        log_top(df_pop, fit)

        for _gen in range(ga_gens):
            elite_idx = np.argsort(fit)[-elite_k:]
            elite = [pop[i].copy() for i in elite_idx]

            mating = tournament_select(pop, fit, ga_pop - elite_k)

            offspring = []
            i = 0
            while i < len(mating):
                p1 = mating[i]
                p2 = mating[i + 1] if i + 1 < len(mating) else mating[0]
                if rng.rand() < cx_rate:
                    c1, c2 = uniform_crossover(p1, p2)
                else:
                    c1, c2 = p1.copy(), p2.copy()
                offspring.extend([c1, c2])
                i += 2
            offspring = offspring[: ga_pop - elite_k]

            for j in range(len(offspring)):
                if rng.rand() < mut_rate:
                    offspring[j] = mutate(offspring[j])

            pop = elite + offspring
            df_pop = pd.DataFrame(pop)
            fit = fitness(df_pop)
            log_top(df_pop, fit)

        all_hist = pd.concat(history, axis=0, ignore_index=True)
        all_hist = all_hist.sort_values("fitness", ascending=False).drop_duplicates(subset=feat_cols).reset_index(drop=True)
        all_hist.insert(0, "ScenarioID", scenario_id)

        best = all_hist.iloc[0].copy()
        all_best_rows.append(best)
        all_top_rows.append(all_hist.head(topn_per_scenario).copy())

    best_df = pd.DataFrame(all_best_rows).reset_index(drop=True)
    top_df = pd.concat(all_top_rows, ignore_index=True)
    return best_df, top_df



def run_ga_for_scenarios_debug(
    artifacts: TrainArtifacts,
    df: pd.DataFrame,
    scenarios_df: pd.DataFrame,
    target: str = "GI",
    scenario_num_tol: float = 0.15,
    scenario_min_rows: int = 200,
    scenario_knn_fallback_k: int = 800,
    use_penalty: bool = True,
    penalty_lambda: float = 0.2,
    ga_pop: int = 200,
    ga_gens: int = 60,
    tourn_size: int = 3,
    cx_rate: float = 0.9,
    mut_rate: float = 0.3,
    mut_scale: float = 0.15,
    elite_k: int = 5,
    random_state: int = 42,
    topn_per_scenario: int = 50,
):
    """
    Same as run_ga_for_scenarios, but also returns a debug table per scenario:
    - context_rows
    - number of fixed / tunable features
    - numeric bounds summary
    - categorical pool sizes
    """
    best_df, top_df = run_ga_for_scenarios(
        artifacts=artifacts,
        df=df,
        scenarios_df=scenarios_df,
        target=target,
        scenario_num_tol=scenario_num_tol,
        scenario_min_rows=scenario_min_rows,
        scenario_knn_fallback_k=scenario_knn_fallback_k,
        use_penalty=use_penalty,
        penalty_lambda=penalty_lambda,
        ga_pop=ga_pop,
        ga_gens=ga_gens,
        tourn_size=tourn_size,
        cx_rate=cx_rate,
        mut_rate=mut_rate,
        mut_scale=mut_scale,
        elite_k=elite_k,
        random_state=random_state,
        topn_per_scenario=topn_per_scenario,
    )

    df2 = df.dropna(subset=[target]).copy()
    X = df2.drop(columns=[target])

    feat_cols = artifacts.feat_cols
    cat_cols = artifacts.cat_cols
    num_cols = artifacts.num_cols
    model = artifacts.model
    scaler = artifacts.scaler

    rows = []
    for _, srow in scenarios_df.iterrows():
        scenario_id = str(srow["ScenarioID"]).strip()
        fixed_runtime = {c: srow[c] for c in feat_cols if pd.notna(srow.get(c, np.nan))}
        tunable_feats = [c for c in feat_cols if c not in fixed_runtime]

        X_ctx = filter_by_scenario(
            X=X,
            scenario=fixed_runtime,
            cat_cols=cat_cols,
            num_cols=num_cols,
            num_tol=scenario_num_tol,
            min_rows=scenario_min_rows,
            knn_fallback_k=scenario_knn_fallback_k,
            preprocessor=model.named_steps["pre"],
            scaler=scaler,
        )

        # bounds + pools
        try:
            num_bounds_ctx = quantile_bounds_num(X_ctx, num_cols, q_low=0.05, q_high=0.95) if len(num_cols) else {}
            num_bounds_span_mean = float(np.mean([hi - lo for lo, hi in num_bounds_ctx.values()])) if num_bounds_ctx else np.nan
        except Exception:
            num_bounds_span_mean = np.nan

        cat_pool_sizes = {c: int(pd.Series(X_ctx[c].dropna().unique()).shape[0]) for c in cat_cols}
        cat_pool_total = int(sum(cat_pool_sizes.values())) if cat_pool_sizes else 0

        rows.append({
            "ScenarioID": scenario_id,
            "context_rows": int(len(X_ctx)),
            "fixed_features": int(len(fixed_runtime)),
            "tunable_features": int(len(tunable_feats)),
            "avg_numeric_span": num_bounds_span_mean,
            "total_cat_pool_size": cat_pool_total,
        })

    debug_df = pd.DataFrame(rows)
    return best_df, top_df, debug_df
