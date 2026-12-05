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

from scipy.optimize import differential_evolution
from mealpy import FloatVar, GWO

from botorch.acquisition import qLogExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood

warnings.filterwarnings("ignore")

CSV_PATH = Path("cst_5p7ghz_mimo_sweep.csv")
OUT_CSV = Path("opt_recommendation.csv")

PARAM_COLS = ["il", "lp", "sw"]
TARGET_COLS = ["bw_ghz", "max_s21_db", "gain_dbi", "min_s11_db", "f_res_ghz"]
BOUNDS = np.array([
    [3.95, 4.40],   # il
    [12.60, 13.50], # lp
    [5.50, 6.50],   # sw
], dtype=float)

# Design targets
TARGET_F_GHZ = 5.70
TARGET_S11_DB = -40.0
TARGET_S21_DB = -25.0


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
    df = load_dataset(CSV_PATH)
    X_raw = df[PARAM_COLS].to_numpy(dtype=float)
    Y_raw = df[TARGET_COLS].to_numpy(dtype=float)

    scaler_x = StandardScaler().fit(X_raw)
    X_scaled = scaler_x.transform(X_raw)

    rf_model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_scaled, Y_raw)
    gbr_model = MultiOutputRegressor(
        GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        )
    ).fit(X_scaled, Y_raw)
    print(f"[OK] Surrogates (RandomForest & GradientBoosting) fit on {len(df)} CST rows.")

    def predict_batch(X_pop: np.ndarray) -> np.ndarray:
        X_arr = np.atleast_2d(np.asarray(X_pop, dtype=float))
        X_clipped = np.clip(X_arr, BOUNDS[:, 0], BOUNDS[:, 1])
        X_in = scaler_x.transform(X_clipped)
        pred_rf = rf_model.predict(X_in)
        pred_gbr = gbr_model.predict(X_in)
        return 0.5 * (pred_rf + pred_gbr)

    def predict_dict(x: np.ndarray) -> dict[str, float]:
        vals = predict_batch(np.asarray(x, dtype=float).reshape(1, -1))[0]
        return {col: float(val) for col, val in zip(TARGET_COLS, vals)}

    def scalar_loss(x: np.ndarray) -> float:
        m = predict_dict(x)
        return compute_loss_from_metrics(
            bw_ghz=m["bw_ghz"],
            max_s21_db=m["max_s21_db"],
            gain_dbi=m["gain_dbi"],
            min_s11_db=m["min_s11_db"],
            f_res_ghz=m["f_res_ghz"],
        )

    def format_result(name: str, x: np.ndarray) -> dict[str, float | str]:
        x_clip = np.clip(np.asarray(x, dtype=float), BOUNDS[:, 0], BOUNDS[:, 1])
        m = predict_dict(x_clip)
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
            "pred_min_s11_db": round(m["min_s11_db"], 4),
            "pred_max_s21_db": round(m["max_s21_db"], 4),
            "pred_f_res_ghz": round(m["f_res_ghz"], 4),
            "pred_bw_ghz": round(m["bw_ghz"], 4),
            "pred_gain_dbi": round(m["gain_dbi"], 4),
            "loss": round(loss_val, 4),
        }

    # A. pymoo (NSGA-II)
    class AntennaProblem(Problem):
        def __init__(self):
            super().__init__(
                n_var=len(PARAM_COLS),
                n_obj=3,
                n_ieq_constr=2,
                xl=BOUNDS[:, 0],
                xu=BOUNDS[:, 1],
            )

        def _evaluate(self, X_pop, out, *args, **kwargs):
            preds = predict_batch(X_pop)
            bw = preds[:, 0]
            s21 = preds[:, 1]
            s11 = preds[:, 3]
            f_res = preds[:, 4]
            out["F"] = np.column_stack([-bw, s11, np.abs(f_res - TARGET_F_GHZ)])
            # Feasible when min_s11_db <= -15 dB and max_s21_db <= -25 dB
            out["G"] = np.column_stack([s11 - (-15.0), s21 - TARGET_S21_DB])

    res_nsga = pymoo_minimize(
        AntennaProblem(),
        NSGA2(pop_size=24),
        termination=("n_eval", 240),
        seed=42,
        verbose=False,
    )
    nsga_cands = res_nsga.X if res_nsga.X is not None else res_nsga.pop.get("X")
    nsga_cands = np.atleast_2d(nsga_cands)
    nsga_best_x = min(nsga_cands, key=scalar_loss)
    print("[OK] pymoo (NSGA-II) completed.")

    # B. Differential Evolution (SciPy)
    res_de = differential_evolution(
        scalar_loss,
        bounds=[(float(lo), float(hi)) for lo, hi in BOUNDS],
        maxiter=15,
        popsize=6,
        seed=42,
        polish=True,
    )
    print("[OK] SciPy Differential Evolution completed.")

    # C. Grey Wolf Optimizer (mealpy)
    gwo_problem = {
        "bounds": FloatVar(lb=BOUNDS[:, 0].tolist(), ub=BOUNDS[:, 1].tolist(), name="params"),
        "minmax": "min",
        "obj_func": scalar_loss,
        "log_to": None,
    }
    res_gwo = GWO.OriginalGWO(epoch=20, pop_size=12).solve(gwo_problem, seed=42)
    print("[OK] mealpy GWO completed.")

    # D. BoTorch (GP Bayesian Optimization)
    torch.manual_seed(42)
    tkwargs = {"dtype": torch.double}
    span = BOUNDS[:, 1] - BOUNDS[:, 0]
    train_u = torch.tensor((X_raw - BOUNDS[:, 0]) / span, **tkwargs)
    train_y = torch.tensor(
        [
            [-compute_loss_from_metrics(row[0], row[1], row[2], row[3], row[4])]
            for row in Y_raw
        ],
        **tkwargs,
    )
    unit_bounds = torch.stack([
        torch.zeros(len(PARAM_COLS), **tkwargs),
        torch.ones(len(PARAM_COLS), **tkwargs),
    ])

    for _ in range(10):
        gp = SingleTaskGP(train_u, train_y, outcome_transform=Standardize(m=1))
        mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
        fit_gpytorch_mll(mll)
        acqf = qLogExpectedImprovement(model=gp, best_f=train_y.max())
        cand_u, _ = optimize_acqf(
            acqf,
            bounds=unit_bounds,
            q=1,
            num_restarts=5,
            raw_samples=64,
        )
        cand_x = BOUNDS[:, 0] + cand_u.squeeze(0).detach().cpu().numpy() * span
        cand_y = torch.tensor([[-scalar_loss(cand_x)]], **tkwargs)
        train_u = torch.cat([train_u, cand_u], dim=0)
        train_y = torch.cat([train_y, cand_y], dim=0)

    best_bo_idx = int(torch.argmax(train_y))
    best_bo_x = BOUNDS[:, 0] + train_u[best_bo_idx].detach().cpu().numpy() * span
    print("[OK] BoTorch GP-BO completed.")

    summary_rows = [
        format_result("NSGA-II (pymoo)", nsga_best_x),
        format_result("DiffEvolution (SciPy)", res_de.x),
        format_result("GWO (mealpy)", res_gwo.solution),
        format_result("GP-BO (BoTorch)", best_bo_x),
    ]
    summary_df = pd.DataFrame(summary_rows).sort_values("loss").reset_index(drop=True)

    print("\nOptimizer Comparison (sorted by lowest loss):")
    print(summary_df.to_string(index=False))

    best_row = summary_df.drop(columns=["optimizer"]).iloc[[0]]
    best_row.to_csv(OUT_CSV, index=False)
    print(f"\nBest overall recommendation ({summary_df.iloc[0]['optimizer']}) saved to {OUT_CSV}:")
    print(best_row.to_string(index=False))


if __name__ == "__main__":
    main()
