import math
import re
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(".")
OUT_CSV = DATA_DIR / "cst_5p7ghz_mimo_sweep.csv"
GAIN_DBI = 3.969
CSV_COLUMNS = ["il", "lp", "sw", "bw_ghz", "max_s21_db", "gain_dbi", "min_s11_db", "f_res_ghz"]

# ==============================================================================
# UPDATE INPUT FILE NAMES HERE when you export new CST runs:
# Append new S11/S21 files to keep all previous runs + new runs together,
# or replace the list with only the files you want included.
# ==============================================================================
S11_FILES = [
    DATA_DIR / "S11_DATA.txt",
    DATA_DIR / "S11_Data1.txt",
]
S21_FILES = [
    DATA_DIR / "S21_DATA.txt",
    DATA_DIR / "S21_Data1.txt",
]
# Optional reciprocal / port-2 files (for reference/inspection)
S12_FILES = [
    DATA_DIR / "S12_DATA.txt",
    DATA_DIR / "S12_Data1.txt",
]
S22_FILES = [
    DATA_DIR / "S22_DATA.txt",
    DATA_DIR / "S22_Data1.txt",
]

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


def _load_blocks_from_files(filepaths: list[Path]) -> list[dict]:
    all_blocks: list[dict] = []
    for path in filepaths:
        if not path.exists():
            raise FileNotFoundError(f"Configured input file not found: {path}")
        blocks = load_cst_blocks(path)
        if not blocks:
            raise ValueError(f"No valid curves parsed from {path}")
        for b in blocks:
            b["source"] = path.name
        all_blocks.extend(blocks)
    return all_blocks


def _has_il_lp_sw(block: dict) -> bool:
    p = block["params"]
    return "il" in p and "lp" in p and "sw" in p


def _find_matching_block(blocks: list[dict], il: float, lp: float, sw: float) -> dict | None:
    for b in blocks:
        if not _has_il_lp_sw(b):
            continue
        p = b["params"]
        if (
            math.isclose(p["il"], il, abs_tol=1e-4)
            and math.isclose(p["lp"], lp, abs_tol=1e-4)
            and math.isclose(p["sw"], sw, abs_tol=1e-4)
        ):
            return b
    return None


def main() -> None:
    use_configured_files = bool(S11_FILES and S21_FILES)

    rows_out: list[dict[str, float]] = []
    skipped_runs: list[dict] = []

    if use_configured_files:
        s11_blocks = _load_blocks_from_files(S11_FILES)
        s21_blocks = _load_blocks_from_files(S21_FILES)

        if all(_has_il_lp_sw(b) for b in s11_blocks) and all(_has_il_lp_sw(b) for b in s21_blocks):
            seen_keys: set[tuple[float, float, float]] = set()
            for b11 in s11_blocks:
                p = b11["params"]
                il, lp, sw = float(p["il"]), float(p["lp"]), float(p["sw"])
                key = (round(il, 4), round(lp, 4), round(sw, 4))
                if key in seen_keys:
                    continue
                b21 = _find_matching_block(s21_blocks, il, lp, sw)
                if b21 is None:
                    print(f"Warning: no matching S21 block for (il={il}, lp={lp}, sw={sw}) from {b11['source']}; skipping.")
                    continue
                seen_keys.add(key)
                metrics = compute_curve_metrics(b11["freqs"], b11["db"], b21["freqs"], b21["db"], f_min=5.2, f_max=6.2)
                rows_out.append({
                    "il": il,
                    "lp": lp,
                    "sw": sw,
                    "bw_ghz": metrics["bw_ghz"],
                    "max_s21_db": metrics["max_s21_db"],
                    "gain_dbi": float(GAIN_DBI),
                    "min_s11_db": metrics["min_s11_db"],
                    "f_res_ghz": metrics["f_res_ghz"],
                })
        else:
            for idx, item in enumerate(RUNS):
                b11 = _match_block_for_run(s11_blocks, item, idx, len(RUNS))
                b21 = _match_block_for_run(s21_blocks, item, idx, len(RUNS))
                if b11 is None or b21 is None:
                    skipped_runs.append(item)
                    continue
                metrics = compute_curve_metrics(b11["freqs"], b11["db"], b21["freqs"], b21["db"], f_min=5.2, f_max=6.2)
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
    else:
        for item in RUNS:
            r = item["run"]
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
            metrics = compute_curve_metrics(b11[0]["freqs"], b11[0]["db"], b21[0]["freqs"], b21[0]["db"], f_min=5.2, f_max=6.2)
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
        s12_avail = [p.name for p in S12_FILES if p.exists()]
        s22_avail = [p.name for p in S22_FILES if p.exists()]
        raise RuntimeError(
            f"No matching runs found in S11_FILES={S11_FILES} / S21_FILES={S21_FILES} "
            f"(available S12={s12_avail}, S22={s22_avail})."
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
    print(f"Loaded {len(df)} run(s) -> {OUT_CSV}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()