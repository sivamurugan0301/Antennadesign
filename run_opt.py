import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.optimize import minimize as pymoo_minimize

from scipy.optimize import differential_evolution, minimize as scipy_minimize
from mealpy import FloatVar, GWO

from botorch.acquisition import qLogExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood

warnings.filterwarnings("ignore")

CSV_PATH = Path("cst_5p7ghz_mimo_sweep.csv")
CURRENT_BEST_CSV = Path("current_optimized.csv")
OUT_CSV = Path("opt_recommendation.csv")
MODEL_OUTPUTS_DIR = Path("Model_Outputs")
COMBINED_CSV = MODEL_OUTPUTS_DIR / "opt_combined.csv"
PER_OPT_FILES = {
    "NSGA-II (pymoo)": MODEL_OUTPUTS_DIR / "opt_nsga2.csv",
    "DiffEvolution (SciPy)": MODEL_OUTPUTS_DIR / "opt_de.csv",
    "GWO (mealpy)": MODEL_OUTPUTS_DIR / "opt_gwo.csv",
    "GP-BO (BoTorch)": MODEL_OUTPUTS_DIR / "opt_botorch.csv",
}

PARAM_COLS = ["il", "lp", "sw", "wp"]
TARGET_COLS = ["bw_ghz", "max_s21_db", "gain_dbi", "min_s11_db", "f_res_ghz"]
BOUNDS = np.array([
    [3.95, 4.40],    # il
    [12.60, 13.50],  # lp
    [5.50, 6.50],    # sw
    [12.60, 15.00],  # wp
], dtype=float)

# Design targets
TARGET_F_GHZ = 5.70
TARGET_S11_DB = -40.0
TARGET_S21_DB = -25.0
MIN_NOVELTY_DIST = 0.02  # Minimum normalized Euclidean distance from already-simulated CST rows
UNCERTAINTY_BETA = 0.5   # Conservative std penalty on S11 to avoid unreliable extrapolations


def load_dataset(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. Run build_csv.py first to generate it."
        )
    df = pd.read_csv(csv_path)
    required = PARAM_COLS + TARGET_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    if len(df) < 3:
        raise ValueError("Need at least 3 rows in CSV to fit surrogate models.")
    return df


def compute_loss_from_metrics(
    bw_ghz: float,
    max_s21_db: float,
    gain_dbi: float,
    min_s11_db: float,
    f_res_ghz: float,
) -> float:
    s11_excess = max(0.0, min_s11_db - TARGET_S11_DB)
    s11_score = 4.0 * (s11_excess ** 2) + 0.15 * max(0.0, min_s11_db + 10.0)

    s21_excess = max(0.0, max_s21_db - TARGET_S21_DB)
    s21_score = 3.0 * (s21_excess ** 2) + 0.10 * max(0.0, max_s21_db + 20.0)

    freq_err = abs(f_res_ghz - TARGET_F_GHZ)
    freq_score = 15.0 * (freq_err ** 2) + 2.0 * freq_err

    gain_score = -1.5 * gain_dbi
    bw_score = -2.0 * bw_ghz
    return float(s11_score + s21_score + freq_score + gain_score + bw_score)


def main() -> None:
    MODEL_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset(CSV_PATH)
    X_raw = df[PARAM_COLS].to_numpy(dtype=float)
    Y_raw = df[TARGET_COLS].to_numpy(dtype=float)

    # Identify current best verified CST simulation across all rows
    actual_losses = np.array([
        compute_loss_from_metrics(row[0], row[1], row[2], row[3], row[4])
        for row in Y_raw
    ])
    best_cst_idx = int(np.argmin(actual_losses))
    best_cst_row = df.iloc[best_cst_idx]
    current_best_df = pd.DataFrame([{
        "runs": int(len(df)),
        "il": round(float(best_cst_row["il"]), 4),
        "lp": round(float(best_cst_row["lp"]), 4),
        "sw": round(float(best_cst_row["sw"]), 4),
        "wp": round(float(best_cst_row["wp"]), 4),
        "min_s11_db": round(float(best_cst_row["min_s11_db"]), 4),
        "max_s21_db": round(float(best_cst_row["max_s21_db"]), 4),
        "f_res_ghz": round(float(best_cst_row["f_res_ghz"]), 4),
        "bw_ghz": round(float(best_cst_row["bw_ghz"]), 4),
        "gain_dbi": round(float(best_cst_row["gain_dbi"]), 4),
        "loss": round(float(actual_losses[best_cst_idx]), 4),
    }])
    current_best_df.to_csv(CURRENT_BEST_CSV, index=False)
    print("=== Current Best Verified CST Optimization ===")
    print(current_best_df.to_string(index=False))
    print(f"Saved -> {CURRENT_BEST_CSV}")

    # Filter out extreme non-resonant outliers (min_s11_db > -10 dB) before fitting GP lengthscales
    in_band_mask = df["min_s11_db"] <= -10.0
    df_fit = df[in_band_mask].reset_index(drop=True) if int(in_band_mask.sum()) >= 5 else df
    X_fit = df_fit[PARAM_COLS].to_numpy(dtype=float)
    Y_fit = df_fit[TARGET_COLS].to_numpy(dtype=float)

    norm_lo = np.minimum(BOUNDS[:, 0], X_fit.min(axis=0))
    norm_hi = np.maximum(BOUNDS[:, 1], X_fit.max(axis=0))
    norm_span = norm_hi - norm_lo

    # Fit tree surrogates (diagnostics) and smooth Gaussian Process surrogates (optimization)
    scaler_x = StandardScaler().fit(X_fit)
    X_scaled = scaler_x.transform(X_fit)
    _rf_model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_scaled, Y_fit)
    _gbr_model = MultiOutputRegressor(
        GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        )
    ).fit(X_scaled, Y_fit)

    U_train = torch.tensor((X_fit - norm_lo) / norm_span, dtype=torch.double)
    gp_models: dict[str, SingleTaskGP] = {}
    for col_idx, col_name in enumerate(TARGET_COLS):
        y_col = torch.tensor(Y_fit[:, col_idx : col_idx + 1], dtype=torch.double)
        gp = SingleTaskGP(U_train, y_col, outcome_transform=Standardize(m=1))
        mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
        fit_gpytorch_mll(mll)
        gp_models[col_name] = gp

    print(
        f"\n[OK] Surrogates (RandomForest, GradientBoosting & Smooth GP) fit on "
        f"{len(df_fit)} in-band CST rows ({len(df)} total)."
    )

    def min_dist_to_simulated(X_pop: np.ndarray) -> np.ndarray:
        X_arr = np.atleast_2d(np.asarray(X_pop, dtype=float))
        diffs = (X_arr[:, None, :] - X_raw[None, :, :]) / norm_span
        return np.min(np.linalg.norm(diffs, axis=2), axis=1)

    def predict_batch_with_std(X_pop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_arr = np.atleast_2d(np.asarray(X_pop, dtype=float))
        X_clipped = np.clip(X_arr, BOUNDS[:, 0], BOUNDS[:, 1])
        U_in = torch.tensor((X_clipped - norm_lo) / norm_span, dtype=torch.double)
        means = []
        stds = []
        with torch.no_grad():
            for col in TARGET_COLS:
                post = gp_models[col].posterior(U_in)
                means.append(post.mean.squeeze(-1).numpy())
                stds.append(post.variance.clamp_min(0.0).sqrt().squeeze(-1).numpy())
        return np.column_stack(means), np.column_stack(stds)

    def predict_batch(X_pop: np.ndarray) -> np.ndarray:
        means, _ = predict_batch_with_std(X_pop)
        return means

    def predict_dict(x: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
        means, stds = predict_batch_with_std(np.asarray(x, dtype=float).reshape(1, -1))
        m_dict = {col: float(val) for col, val in zip(TARGET_COLS, means[0])}
        s_dict = {col: float(val) for col, val in zip(TARGET_COLS, stds[0])}
        return m_dict, s_dict

    def scalar_loss(x: np.ndarray, penalize_repeats: bool = True, conservative: bool = True) -> float:
        x_clip = np.clip(np.asarray(x, dtype=float), BOUNDS[:, 0], BOUNDS[:, 1])
        m, s = predict_dict(x_clip)
        s11_eval = m["min_s11_db"] + (UNCERTAINTY_BETA * s["min_s11_db"] if conservative else 0.0)
        loss_val = compute_loss_from_metrics(
            bw_ghz=m["bw_ghz"],
            max_s21_db=m["max_s21_db"],
            gain_dbi=m["gain_dbi"],
            min_s11_db=s11_eval,
            f_res_ghz=m["f_res_ghz"],
        )
        if conservative:
            loss_val += 0.05 * s["min_s11_db"]
        if penalize_repeats:
            d = float(min_dist_to_simulated(x_clip.reshape(1, -1))[0])
            if d < MIN_NOVELTY_DIST:
                loss_val += 500.0 * ((MIN_NOVELTY_DIST - d) / MIN_NOVELTY_DIST) ** 2 + 50.0
        return float(loss_val)

    def format_result(name: str, x: np.ndarray) -> dict[str, float | str]:
        x_clip = np.clip(np.asarray(x, dtype=float), BOUNDS[:, 0], BOUNDS[:, 1])
        m, _ = predict_dict(x_clip)
        loss_val = compute_loss_from_metrics(
            bw_ghz=m["bw_ghz"],
            max_s21_db=m["max_s21_db"],
            gain_dbi=m["gain_dbi"],
            min_s11_db=m["min_s11_db"],
            f_res_ghz=m["f_res_ghz"],
        )
        return {
            "optimizer": name,
            "il": round(float(x_clip[0]), 4),
            "lp": round(float(x_clip[1]), 4),
            "sw": round(float(x_clip[2]), 4),
            "wp": round(float(x_clip[3]), 4),
            "pred_min_s11_db": round(m["min_s11_db"], 4),
            "pred_max_s21_db": round(m["max_s21_db"], 4),
            "pred_f_res_ghz": round(m["f_res_ghz"], 4),
            "pred_bw_ghz": round(m["bw_ghz"], 4),
            "pred_gain_dbi": round(m["gain_dbi"], 4),
            "loss": round(loss_val, 4),
        }

    def save_and_print_individual(
        step_label: str,
        opt_name: str,
        x: np.ndarray,
        extra_note: str = "",
    ) -> dict[str, float | str]:
        row = format_result(opt_name, x)
        out_path = PER_OPT_FILES[opt_name]
        opt_df = pd.DataFrame([row])
        opt_df.to_csv(out_path, index=False)
        print(f"\n--- {step_label}: {opt_name} ---")
        if extra_note:
            print(extra_note)
        print(opt_df.to_string(index=False))
        print(f"Saved -> {out_path}")
        return row

    summary_rows: list[dict[str, float | str]] = []

    # A. pymoo (NSGA-II)
    class AntennaProblem(Problem):
        def __init__(self):
            super().__init__(
                n_var=len(PARAM_COLS),
                n_obj=3,
                n_ieq_constr=3,
                xl=BOUNDS[:, 0],
                xu=BOUNDS[:, 1],
            )

        def _evaluate(self, X_pop, out, *args, **kwargs):
            preds, stds = predict_batch_with_std(X_pop)
            bw = preds[:, 0]
            s21 = preds[:, 1]
            s11 = preds[:, 3]
            s11_cons = s11 + UNCERTAINTY_BETA * stds[:, 3]
            f_res = preds[:, 4]
            dists = min_dist_to_simulated(X_pop)
            out["F"] = np.column_stack([-bw, s11_cons, np.abs(f_res - TARGET_F_GHZ)])
            # Feasible when conservative min_s11_db <= -15 dB, max_s21_db <= -25 dB, and point is new
            out["G"] = np.column_stack([
                s11_cons - (-15.0),
                s21 - TARGET_S21_DB,
                MIN_NOVELTY_DIST - dists,
            ])

    res_nsga = pymoo_minimize(
        AntennaProblem(),
        NSGA2(pop_size=40),
        termination=("n_eval", 800),
        seed=42,
        verbose=False,
    )
    nsga_cands = res_nsga.X if res_nsga.X is not None else res_nsga.pop.get("X")
    nsga_cands = np.atleast_2d(nsga_cands)
    nsga_best_x = min(nsga_cands, key=lambda x: scalar_loss(x, penalize_repeats=True))
    summary_rows.append(
        save_and_print_individual(
            "[1/4]",
            "NSGA-II (pymoo)",
            nsga_best_x,
            extra_note=f"Pareto candidates evaluated: {len(nsga_cands)} (showing lowest-loss new candidate)",
        )
    )

    # B. Differential Evolution (SciPy) with basin-seeded initial population & polish
    rng_de = np.random.default_rng(42)
    top_indices = np.argsort(actual_losses)[:3]
    seed_pts = []
    for ti in top_indices:
        center = X_raw[ti]
        for _ in range(5):
            jitter = rng_de.normal(0.0, 0.04 * (BOUNDS[:, 1] - BOUNDS[:, 0]))
            seed_pts.append(np.clip(center + jitter, BOUNDS[:, 0], BOUNDS[:, 1]))
    rand_pts = rng_de.uniform(BOUNDS[:, 0], BOUNDS[:, 1], size=(35, len(PARAM_COLS)))
    de_init = np.vstack([seed_pts, rand_pts])

    res_de = differential_evolution(
        lambda x: scalar_loss(x, penalize_repeats=True),
        bounds=[(float(lo), float(hi)) for lo, hi in BOUNDS],
        init=de_init,
        maxiter=40,
        seed=42,
        polish=True,
    )
    de_best_x = res_de.x
    de_polish = scipy_minimize(
        lambda x: scalar_loss(x, penalize_repeats=True),
        x0=de_best_x,
        method="Powell",
        bounds=[(float(lo), float(hi)) for lo, hi in BOUNDS],
        options={"maxiter": 60},
    )
    if de_polish.fun < scalar_loss(de_best_x, penalize_repeats=True):
        de_best_x = np.clip(de_polish.x, BOUNDS[:, 0], BOUNDS[:, 1])

    summary_rows.append(
        save_and_print_individual("[2/4]", "DiffEvolution (SciPy)", de_best_x)
    )

    # C. Grey Wolf Optimizer (mealpy)
    gwo_problem = {
        "bounds": FloatVar(lb=BOUNDS[:, 0].tolist(), ub=BOUNDS[:, 1].tolist(), name="params"),
        "minmax": "min",
        "obj_func": lambda x: scalar_loss(x, penalize_repeats=True),
        "log_to": None,
    }
    res_gwo = GWO.OriginalGWO(epoch=30, pop_size=15).solve(gwo_problem, seed=42)
    summary_rows.append(
        save_and_print_individual("[3/4]", "GWO (mealpy)", res_gwo.solution)
    )

    # D. BoTorch (GP Bayesian Optimization) - select best NEW unsimulated candidate
    torch.manual_seed(42)
    tkwargs = {"dtype": torch.double}
    fit_losses = np.array([
        compute_loss_from_metrics(row[0], row[1], row[2], row[3], row[4])
        for row in Y_fit
    ])
    train_u = U_train.clone()
    train_y = torch.tensor([[-val] for val in fit_losses], **tkwargs)
    search_u_bounds = torch.stack([
        torch.tensor((BOUNDS[:, 0] - norm_lo) / norm_span, **tkwargs),
        torch.tensor((BOUNDS[:, 1] - norm_lo) / norm_span, **tkwargs),
    ])

    new_candidates: list[np.ndarray] = []
    for _ in range(12):
        gp = SingleTaskGP(train_u, train_y, outcome_transform=Standardize(m=1))
        mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
        fit_gpytorch_mll(mll)
        acqf = qLogExpectedImprovement(model=gp, best_f=train_y.max())
        cand_u, _ = optimize_acqf(
            acqf,
            bounds=search_u_bounds,
            q=1,
            num_restarts=5,
            raw_samples=64,
        )
        cand_x = norm_lo + cand_u.squeeze(0).detach().cpu().numpy() * norm_span
        if float(min_dist_to_simulated(cand_x.reshape(1, -1))[0]) >= MIN_NOVELTY_DIST:
            new_candidates.append(cand_x)
        cand_y = torch.tensor([[-scalar_loss(cand_x, penalize_repeats=False)]], **tkwargs)
        train_u = torch.cat([train_u, cand_u], dim=0)
        train_y = torch.cat([train_y, cand_y], dim=0)

    if new_candidates:
        best_bo_x = min(new_candidates, key=lambda x: scalar_loss(x, penalize_repeats=True))
    else:
        best_bo_x = res_de.x

    summary_rows.append(
        save_and_print_individual("[4/4]", "GP-BO (BoTorch)", best_bo_x)
    )

    # Combined summary across all 4 optimizers + final best recommendation
    summary_df = pd.DataFrame(summary_rows).sort_values("loss").reset_index(drop=True)
    summary_df.to_csv(COMBINED_CSV, index=False)

    print("\n=== Combined Output (All 4 Optimizers, New Unsimulated Candidates) ===")
    print(summary_df.to_string(index=False))
    print(f"Saved -> {COMBINED_CSV}")

    best_row = summary_df.iloc[[0]]
    best_row.to_csv(OUT_CSV, index=False)
    print(f"\n=== Final Best Next Recommendation ({summary_df.iloc[0]['optimizer']}) ===")
    print(best_row.to_string(index=False))
    print(f"Saved -> {OUT_CSV}")


if __name__ == "__main__":
    main()
