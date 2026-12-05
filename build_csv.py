import math
import re
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(".")
OUT_CSV = DATA_DIR / "cst_5p7ghz_mimo_sweep.csv"
GAIN_DBI = 3.969
CSV_COLUMNS = ["il", "lp", "sw", "bw_ghz", "max_s21_db", "gain_dbi", "min_s11_db", "f_res_ghz"]

# Update il, lp, sw for each run (1..10); gain_dbi uses GAIN_DBI (3.969)
RUNS = [
    {"run": 1, "il": 4.18, "lp": 13.06, "sw": 6.00, "gain_dbi": GAIN_DBI},
    {"run": 2, "il": 4.05, "lp": 12.86, "sw": 5.77, "gain_dbi": GAIN_DBI},
    {"run": 3, "il": 4.30, "lp": 13.26, "sw": 6.23, "gain_dbi": GAIN_DBI},
    {"run": 4, "il": 4.08, "lp": 13.21, "sw": 5.83, "gain_dbi": GAIN_DBI},
    {"run": 5, "il": 4.27, "lp": 12.91, "sw": 6.17, "gain_dbi": GAIN_DBI},
    {"run": 6, "il": 4.11, "lp": 13.01, "sw": 6.10, "gain_dbi": GAIN_DBI},
    {"run": 7, "il": 4.24, "lp": 13.11, "sw": 5.90, "gain_dbi": GAIN_DBI},
    {"run": 8, "il": 4.14, "lp": 13.32, "sw": 5.70, "gain_dbi": GAIN_DBI},
    {"run": 9, "il": 4.21, "lp": 12.80, "sw": 6.30, "gain_dbi": GAIN_DBI},
    {"run": 10, "il": 4.18, "lp": 13.16, "sw": 6.03, "gain_dbi": GAIN_DBI},
]

_PARAM_LINE_RE = re.compile(r"^#\s*Parameters\s*=\s*\{([^}]*)\}", re.IGNORECASE)
_RUN_LABEL_RE = re.compile(r"\((\d+)\)")


def _parse_params_block(param_text: str) -> dict[str, float]:
    params: dict[str, float] = {}
    for item in param_text.split(";"):
        if "=" not in item:
            continue
        key, val = item.split("=", 1)
        key = key.strip().lower()
        try:
            params[key] = float(val.strip())
        except ValueError:
            continue
    return params


def load_cst_blocks(filepath: Path) -> list[dict]:
    """Load one or more frequency/dB curve blocks from a CST ASCII export file.

    Supports:
    - Single-curve 2-column files (with or without CST '#' headers)
    - Multi-block CST sweep exports separated by '#Parameters = {...}' headers
    - Multi-column tables (frequency + N dB columns)
    """
    blocks: list[dict] = []
    current_params: dict[str, float] = {}
    current_label: str | None = None
    current_rows: list[list[float]] = []

    def flush_block():
        nonlocal current_rows, current_params, current_label
        if not current_rows:
            return
        arr = np.array(current_rows, dtype=float)
        freqs = arr[:, 0]
        if arr.shape[1] == 2:
            blocks.append({
                "params": current_params,
                "label": current_label,
                "freqs": freqs,
                "db": arr[:, 1],
            })
        else:
            for col_idx in range(1, arr.shape[1]):
                blocks.append({
                    "params": current_params if col_idx == 1 else {},
                    "label": f"col{col_idx}",
                    "freqs": freqs,
                    "db": arr[:, col_idx],
                })
        current_rows = []
        current_params = {}
        current_label = None

    with filepath.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue

            param_match = _PARAM_LINE_RE.match(stripped)
            if param_match:
                flush_block()
                current_params = _parse_params_block(param_match.group(1))
                continue

            if stripped.startswith(("#", "/", "!", "Freq", "f")):
                if "Frequency" in stripped:
                    label_match = _RUN_LABEL_RE.search(stripped)
                    if label_match:
                        current_label = label_match.group(1)
                continue

            cleaned = stripped.replace(",", " ").replace(";", " ")
            parts = cleaned.split()
            if len(parts) >= 2:
                try:
                    numeric = [float(p) for p in parts]
                except ValueError:
                    continue
                current_rows.append(numeric)

    flush_block()
    return blocks


def _match_block_for_run(blocks: list[dict], item: dict, idx: int, total_runs: int) -> dict | None:
    """Match a RUNS entry to its corresponding CST block by (il, lp, sw) or position."""
    has_params = any(
        all(k in b["params"] for k in ("il", "lp", "sw"))
        for b in blocks
    )
    if has_params:
        for b in blocks:
            p = b["params"]
            if (
                "il" in p and "lp" in p and "sw" in p
                and math.isclose(p["il"], item["il"], abs_tol=1e-4)
                and math.isclose(p["lp"], item["lp"], abs_tol=1e-4)
                and math.isclose(p["sw"], item["sw"], abs_tol=1e-4)
            ):
                return b
        return None

    if len(blocks) == 1:
        return blocks[0]
    if len(blocks) == total_runs:
        return blocks[idx]
    if idx < len(blocks):
        return blocks[idx]
    return None


def compute_curve_metrics(
    f11: np.ndarray,
    s11_db: np.ndarray,
    f21: np.ndarray,
    s21_db: np.ndarray,
    f_min: float = 5.2,
    f_max: float = 6.2,
) -> dict[str, float]:
    mask11 = (f11 >= f_min) & (f11 <= f_max)
    f_band = f11[mask11]
    s_band = s11_db[mask11]
    if len(f_band) == 0:
        raise ValueError(f"No S11 data points found in [{f_min}, {f_max}] GHz.")

    # Minimum (deepest dip) of S11 and its resonant frequency
    min_idx = int(np.argmin(s_band))
    min_s11_db = float(np.min(s_band))
    f_res_ghz = float(f_band[min_idx])

    # -10 dB bandwidth
    below_10 = f_band[s_band <= -10.0]
    bw_ghz = float(below_10[-1] - below_10[0]) if len(below_10) >= 2 else 0.0

    # Maximum (least negative / worst isolation) of S21 in band
    mask21 = (f21 >= f_min) & (f21 <= f_max)
    s21_band = s21_db[mask21]
    if len(s21_band) == 0:
        raise ValueError(f"No S21 data points found in [{f_min}, {f_max}] GHz.")
    max_s21_db = float(np.max(s21_band))

    return {
        "bw_ghz": round(bw_ghz, 4),
        "max_s21_db": round(max_s21_db, 4),
        "min_s11_db": round(min_s11_db, 4),
        "f_res_ghz": round(f_res_ghz, 4),
    }


def main() -> None:
    s11_main = DATA_DIR / "S11_DATA.txt"
    s21_main = DATA_DIR / "S21_DATA.txt"
    # Optional reciprocal/port-2 files kept handy for inspection if needed
    s12_alt = DATA_DIR / "S12_DATA.txt"
    s22_alt = DATA_DIR / "S22_DATA.txt"

    use_bulk_files = s11_main.exists() and s21_main.exists()
    s11_blocks = load_cst_blocks(s11_main) if use_bulk_files else []
    s21_blocks = load_cst_blocks(s21_main) if use_bulk_files else []

    if use_bulk_files:
        if not s11_blocks:
            raise ValueError(f"No valid curves parsed from {s11_main}")
        if not s21_blocks:
            raise ValueError(f"No valid curves parsed from {s21_main}")

    rows_out = []
    skipped_runs = []
    for idx, item in enumerate(RUNS):
        r = item["run"]
        if use_bulk_files:
            b11 = _match_block_for_run(s11_blocks, item, idx, len(RUNS))
            b21 = _match_block_for_run(s21_blocks, item, idx, len(RUNS))
            if b11 is None or b21 is None:
                skipped_runs.append(item)
                continue
            f11, s11_db = b11["freqs"], b11["db"]
            f21, s21_db = b21["freqs"], b21["db"]
        else:
            s11_file = DATA_DIR / f"s11_run{r}.txt"
            s21_file = DATA_DIR / f"s21_run{r}.txt"
            if not s11_file.exists() or not s21_file.exists():
                skipped_runs.append(item)
                continue
            b11 = load_cst_blocks(s11_file)
            b21 = load_cst_blocks(s21_file)
            if not b11 or not b21:
                skipped_runs.append(item)
                continue
            f11, s11_db = b11[0]["freqs"], b11[0]["db"]
            f21, s21_db = b21[0]["freqs"], b21[0]["db"]

        metrics = compute_curve_metrics(f11, s11_db, f21, s21_db, f_min=5.2, f_max=6.2)
        rows_out.append({
            "il": float(item["il"]),
            "lp": float(item["lp"]),
            "sw": float(item["sw"]),
            "bw_ghz": metrics["bw_ghz"],
            "max_s21_db": metrics["max_s21_db"],
            "gain_dbi": float(GAIN_DBI),
            "min_s11_db": metrics["min_s11_db"],
            "f_res_ghz": metrics["f_res_ghz"],
        })

    if not rows_out:
        raise RuntimeError(
            f"No matching runs found. Checked {s11_main}/{s21_main} "
            f"(also available: S12={s12_alt.exists()}, S22={s22_alt.exists()})."
        )

    if skipped_runs:
        skipped_desc = ", ".join(
            f"run {x['run']} (il={x['il']}, lp={x['lp']}, sw={x['sw']})"
            for x in skipped_runs
        )
        print(f"Warning: skipped missing run(s) not present in input files: {skipped_desc}")

    df = pd.DataFrame(rows_out, columns=CSV_COLUMNS)
    if df.isna().any().any():
        raise ValueError("Generated DataFrame contains NaN values.")

    df.to_csv(OUT_CSV, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()