import math
import re
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "DATA"
OUT_CSV = BASE_DIR / "cst_5p7ghz_mimo_sweep.csv"
DEFAULT_DATA_GAIN_DBI = 3.969
CSV_COLUMNS = ["il", "lp", "sw", "wp", "bw_ghz", "max_s21_db", "gain_dbi", "min_s11_db", "f_res_ghz"]

# Combined output files generated in the workspace root (DATA + DATA1 + DATA2 + ...)
COMBINED_S_FILES = {
    "S11": BASE_DIR / "S11.txt",
    "S12": BASE_DIR / "S12.txt",
    "S21": BASE_DIR / "S21.txt",
    "S22": BASE_DIR / "S22.txt",
}

# Optional manual parameters for folders exported without '#Parameters = {...}' (e.g., DATA7)
# Example: FOLDER_PARAMS = {"DATA7": {"il": 4.18, "lp": 13.02, "sw": 6.04, "wp": 13.02}}
FOLDER_PARAMS: dict[str, dict[str, float]] = {}

# Fallback run table (used only if CST exports lack '#Parameters = {...}' headers)
RUNS = [
    {"run": 1, "il": 4.18, "lp": 13.06, "sw": 6.00, "gain_dbi": DEFAULT_DATA_GAIN_DBI},
    {"run": 2, "il": 4.05, "lp": 12.86, "sw": 5.77, "gain_dbi": DEFAULT_DATA_GAIN_DBI},
    {"run": 3, "il": 4.30, "lp": 13.26, "sw": 6.23, "gain_dbi": DEFAULT_DATA_GAIN_DBI},
    {"run": 4, "il": 4.08, "lp": 13.21, "sw": 5.83, "gain_dbi": DEFAULT_DATA_GAIN_DBI},
    {"run": 5, "il": 4.27, "lp": 12.91, "sw": 6.17, "gain_dbi": DEFAULT_DATA_GAIN_DBI},
    {"run": 6, "il": 4.11, "lp": 13.01, "sw": 6.10, "gain_dbi": DEFAULT_DATA_GAIN_DBI},
    {"run": 7, "il": 4.24, "lp": 13.11, "sw": 5.90, "gain_dbi": DEFAULT_DATA_GAIN_DBI},
    {"run": 8, "il": 4.14, "lp": 13.32, "sw": 5.70, "gain_dbi": DEFAULT_DATA_GAIN_DBI},
    {"run": 9, "il": 4.21, "lp": 12.80, "sw": 6.30, "gain_dbi": DEFAULT_DATA_GAIN_DBI},
    {"run": 10, "il": 4.18, "lp": 13.16, "sw": 6.03, "gain_dbi": DEFAULT_DATA_GAIN_DBI},
]

_PARAM_LINE_RE = re.compile(r"^#\s*Parameters\s*=\s*\{([^}]*)\}", re.IGNORECASE)
_RUN_LABEL_RE = re.compile(r"\((\d+)\)")
_DATA_FOLDER_RE = re.compile(r"^DATA(\d*)$", re.IGNORECASE)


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
    """Load one or more frequency/dB curve blocks from a CST ASCII export file."""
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
                    if current_rows:
                        flush_block()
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


def parse_gain_file(filepath: Path) -> float:
    """Extract peak gain (dBi) from a CST farfield gain export or 2-column gain curve."""
    gain_col_idx: int | None = None
    is_farfield = False
    numeric_rows: list[list[float]] = []

    with filepath.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith(("-", "#", "/", "!")):
                continue

            if "Abs(Gain)" in stripped or "Theta" in stripped:
                is_farfield = True
                # Farfield columns: Theta, Phi, Abs(Gain), ...
                gain_col_idx = 2
                continue

            if stripped.lower().startswith(("freq", "f ")):
                continue

            parts = stripped.replace(",", " ").replace(";", " ").split()
            try:
                vals = [float(p) for p in parts]
            except ValueError:
                continue
            if vals:
                numeric_rows.append(vals)

    if not numeric_rows:
        raise ValueError(f"No numeric gain data found in {filepath}")

    if is_farfield and gain_col_idx is not None:
        col_vals = [r[gain_col_idx] for r in numeric_rows if len(r) > gain_col_idx]
        return round(float(np.max(col_vals)), 4)

    if len(numeric_rows[0]) >= 3:
        col_vals = [r[2] for r in numeric_rows if len(r) >= 3]
        return round(float(np.max(col_vals)), 4)
    if len(numeric_rows[0]) == 2:
        col_vals = [r[1] for r in numeric_rows if len(r) >= 2]
        return round(float(np.max(col_vals)), 4)
    return round(float(np.max([r[0] for r in numeric_rows])), 4)


def _split_raw_cst_blocks(text: str) -> list[tuple[tuple, str]]:
    """Split a CST export text into (dedup_key, raw_block_text) tuples."""
    raw_blocks: list[list[str]] = []
    current: list[str] = []
    for line in text.splitlines():
        if _PARAM_LINE_RE.match(line.strip()) and current:
            raw_blocks.append(current)
            current = [line]
        else:
            current.append(line)
    if current and any(ln.strip() for ln in current):
        raw_blocks.append(current)

    result: list[tuple[tuple, str]] = []
    for block_lines in raw_blocks:
        block_text = "\n".join(block_lines).strip()
        if not block_text:
            continue
        m = _PARAM_LINE_RE.match(block_lines[0].strip())
        if m:
            p = _parse_params_block(m.group(1))
            if "il" in p and "lp" in p and "sw" in p:
                wp_val = p["wp"] if "wp" in p else p["lp"]
                key: tuple = (
                    "params",
                    round(p["il"], 4),
                    round(p["lp"], 4),
                    round(p["sw"], 4),
                    round(wp_val, 4),
                )
            else:
                key = ("raw", block_text)
        else:
            key = ("raw", block_text)
        result.append((key, block_text))
    return result


def _discover_data_folders() -> list[tuple[int, Path]]:
    """Return [(order_num, folder_path), ...] for DATA, DATA1, DATA2, ..."""
    folders: list[tuple[int, Path]] = []
    for p in BASE_DIR.iterdir():
        if not p.is_dir():
            continue
        m = _DATA_FOLDER_RE.match(p.name)
        if m:
            idx = 0 if m.group(1) == "" else int(m.group(1))
            folders.append((idx, p))
    folders.sort(key=lambda item: item[0])
    return folders


def _find_sp_file_in_folder(folder: Path, sp_prefix: str) -> Path | None:
    """Locate S11_DATA.txt / S11_Data1.txt / S11*.txt inside a DATA* folder."""
    pattern = re.compile(rf"^{re.escape(sp_prefix)}(?:_data\d*)?\.txt$", re.IGNORECASE)
    matches = sorted(
        (p for p in folder.iterdir() if p.is_file() and pattern.match(p.name)),
        key=lambda p: p.name.lower(),
    )
    if matches:
        return matches[0]
    fallback = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.name.lower().startswith(sp_prefix.lower()) and p.suffix.lower() == ".txt"),
        key=lambda p: p.name.lower(),
    )
    return fallback[0] if fallback else None


def _resolve_folder_gain(folder: Path) -> tuple[float, str]:
    """Find a Gain*.txt file inside folder, or fall back to DEFAULT_DATA_GAIN_DBI."""
    gain_files = sorted(
        (
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() == ".txt" and "gain" in p.name.lower()
        ),
        key=lambda p: p.name.lower(),
    )
    if gain_files:
        gain_val = parse_gain_file(gain_files[0])
        return gain_val, f"{folder.name}/{gain_files[0].name} (peak={gain_val} dBi)"
    return DEFAULT_DATA_GAIN_DBI, f"default ({DEFAULT_DATA_GAIN_DBI} dBi)"


def sync_combined_cst_files() -> dict[tuple[float, float, float, float], float]:
    """Merge DATA, DATA1, ... folders into root S11.txt..S22.txt and map each run's gain_dbi."""
    folders = _discover_data_folders()
    gain_by_key: dict[tuple[float, float, float, float], float] = {}

    if not folders:
        return gain_by_key

    merged_by_sp: dict[str, list[str]] = {sp: [] for sp in COMBINED_S_FILES}
    seen_by_sp: dict[str, set[tuple]] = {sp: set() for sp in COMBINED_S_FILES}

    for _, folder in folders:
        folder_gain, gain_desc = _resolve_folder_gain(folder)
        print(f"Folder {folder.name}: gain_dbi = {folder_gain} [{gain_desc}]")

        for sp in COMBINED_S_FILES:
            sp_file = _find_sp_file_in_folder(folder, sp)
            if sp_file is None:
                continue
            text = sp_file.read_text(encoding="utf-8", errors="ignore")
            raw_blocks = _split_raw_cst_blocks(text)
            if folder.name in FOLDER_PARAMS:
                fp = FOLDER_PARAMS[folder.name]
                wp_val = fp.get("wp", fp["lp"])
                injected_hdr = f"#Parameters = {{il={fp['il']}; lp={fp['lp']}; sw={fp['sw']}; wp={wp_val}}}"
                updated_blocks: list[tuple[tuple, str]] = []
                for key, block_text in raw_blocks:
                    if key[0] == "raw":
                        new_text = f"{injected_hdr}\n{block_text}"
                        new_key = ("params", round(fp["il"], 4), round(fp["lp"], 4), round(fp["sw"], 4), round(wp_val, 4))
                        updated_blocks.append((new_key, new_text))
                    else:
                        updated_blocks.append((key, block_text))
                raw_blocks = updated_blocks
            elif sp == "S11" and any(k[0] == "raw" for k, _ in raw_blocks):
                print(
                    f"Warning: {folder.name}/{sp_file.name} has no '#Parameters = {{...}}' header; "
                    f"add it in CST export or set FOLDER_PARAMS['{folder.name}'] in build_csv.py to include it in training."
                )

            for key, block_text in raw_blocks:
                if key not in seen_by_sp[sp]:
                    seen_by_sp[sp].add(key)
                    merged_by_sp[sp].append(block_text)
                if sp == "S11" and key[0] == "params":
                    gain_by_key[(key[1], key[2], key[3], key[4])] = folder_gain

    for sp, combined_path in COMBINED_S_FILES.items():
        if merged_by_sp[sp]:
            new_content = "\n".join(merged_by_sp[sp]) + "\n"
            old_content = (
                combined_path.read_text(encoding="utf-8", errors="ignore")
                if combined_path.exists()
                else None
            )
            if old_content != new_content:
                combined_path.write_text(new_content, encoding="utf-8")

    return gain_by_key


def _has_il_lp_sw(block: dict) -> bool:
    p = block["params"]
    return "il" in p and "lp" in p and "sw" in p


def _find_matching_block(blocks: list[dict], il: float, lp: float, sw: float, wp: float) -> dict | None:
    for b in blocks:
        if not _has_il_lp_sw(b):
            continue
        p = b["params"]
        b_wp = float(p["wp"]) if "wp" in p else float(p["lp"])
        if (
            math.isclose(p["il"], il, abs_tol=1e-4)
            and math.isclose(p["lp"], lp, abs_tol=1e-4)
            and math.isclose(p["sw"], sw, abs_tol=1e-4)
            and math.isclose(b_wp, wp, abs_tol=1e-4)
        ):
            return b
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

    min_idx = int(np.argmin(s_band))
    min_s11_db = float(np.min(s_band))
    f_res_ghz = float(f_band[min_idx])

    below_10 = f_band[s_band <= -10.0]
    bw_ghz = float(below_10[-1] - below_10[0]) if len(below_10) >= 2 else 0.0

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
    gain_by_key = sync_combined_cst_files()

    s11_path = COMBINED_S_FILES["S11"]
    s12_path = COMBINED_S_FILES["S12"]
    s21_path = COMBINED_S_FILES["S21"]
    s22_path = COMBINED_S_FILES["S22"]

    if not s11_path.exists() or not s21_path.exists():
        raise FileNotFoundError(
            f"Missing combined files {s11_path} / {s21_path}. Ensure DATA/ or DATA1/ exists."
        )

    s11_blocks = load_cst_blocks(s11_path)
    s21_blocks = load_cst_blocks(s21_path)
    s12_blocks = load_cst_blocks(s12_path) if s12_path.exists() else []
    s22_blocks = load_cst_blocks(s22_path) if s22_path.exists() else []
    print(
        f"Combined S-parameter blocks -> S11: {len(s11_blocks)}, S12: {len(s12_blocks)}, "
        f"S21: {len(s21_blocks)}, S22: {len(s22_blocks)}"
    )

    rows_out: list[dict[str, float]] = []
    if any(_has_il_lp_sw(b) for b in s11_blocks) and any(_has_il_lp_sw(b) for b in s21_blocks):
        seen_keys: set[tuple[float, float, float, float]] = set()
        for idx, b11 in enumerate(s11_blocks, 1):
            if not _has_il_lp_sw(b11):
                if idx - 1 < len(s21_blocks) and not _has_il_lp_sw(s21_blocks[idx - 1]):
                    m_skip = compute_curve_metrics(
                        b11["freqs"], b11["db"],
                        s21_blocks[idx - 1]["freqs"], s21_blocks[idx - 1]["db"],
                        f_min=5.2, f_max=6.2,
                    )
                    print(f"Skipping unparameterized block #{idx} (metrics: {m_skip})")
                else:
                    print(f"Skipping unparameterized S11 block #{idx} (missing il/lp/sw).")
                continue
            p = b11["params"]
            il, lp, sw = float(p["il"]), float(p["lp"]), float(p["sw"])
            wp = float(p["wp"]) if "wp" in p else lp
            key = (round(il, 4), round(lp, 4), round(sw, 4), round(wp, 4))
            if key in seen_keys:
                continue
            b21 = _find_matching_block(s21_blocks, il, lp, sw, wp)
            if b21 is None:
                print(f"Warning: no matching S21 block for (il={il}, lp={lp}, sw={sw}, wp={wp}); skipping.")
                continue
            seen_keys.add(key)
            metrics = compute_curve_metrics(b11["freqs"], b11["db"], b21["freqs"], b21["db"], f_min=5.2, f_max=6.2)
            run_gain = gain_by_key.get(key, float(DEFAULT_DATA_GAIN_DBI))
            rows_out.append({
                "il": il,
                "lp": lp,
                "sw": sw,
                "wp": wp,
                "bw_ghz": metrics["bw_ghz"],
                "max_s21_db": metrics["max_s21_db"],
                "gain_dbi": float(run_gain),
                "min_s11_db": metrics["min_s11_db"],
                "f_res_ghz": metrics["f_res_ghz"],
            })
    else:
        for idx, item in enumerate(RUNS):
            if idx >= len(s11_blocks) or idx >= len(s21_blocks):
                continue
            metrics = compute_curve_metrics(
                s11_blocks[idx]["freqs"], s11_blocks[idx]["db"],
                s21_blocks[idx]["freqs"], s21_blocks[idx]["db"],
                f_min=5.2, f_max=6.2,
            )
            rows_out.append({
                "il": float(item["il"]),
                "lp": float(item["lp"]),
                "sw": float(item["sw"]),
                "wp": float(item.get("wp", item["lp"])),
                "bw_ghz": metrics["bw_ghz"],
                "max_s21_db": metrics["max_s21_db"],
                "gain_dbi": float(item["gain_dbi"]),
                "min_s11_db": metrics["min_s11_db"],
                "f_res_ghz": metrics["f_res_ghz"],
            })

    if not rows_out:
        raise RuntimeError("No matching runs found to generate CSV.")

    df = pd.DataFrame(rows_out, columns=CSV_COLUMNS)
    if df.isna().any().any():
        raise ValueError("Generated DataFrame contains NaN values.")

    df.to_csv(OUT_CSV, index=False)
    print(f"Loaded {len(df)} run(s) -> {OUT_CSV}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
