"""Core cryptographic evaluation, DCGWO-Logistic demo, and AES-128 image cipher."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Callable

import numpy as np

# Standard AES-128 (Rijndael) S-Box — Primary Benchmark
AES_SBOX = np.array(
    [
        0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB, 0x76,
        0xCA, 0x82, 0xC9, 0x7D, 0xFA, 0x59, 0x47, 0xF0, 0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4, 0x72, 0xC0,
        0xB7, 0xFD, 0x93, 0x26, 0x36, 0x3F, 0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71, 0xD8, 0x31, 0x15,
        0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07, 0x12, 0x80, 0xE2, 0xEB, 0x27, 0xB2, 0x75,
        0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0, 0x52, 0x3B, 0xD6, 0xB3, 0x29, 0xE3, 0x2F, 0x84,
        0x53, 0xD1, 0x00, 0xED, 0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB, 0xBE, 0x39, 0x4A, 0x4C, 0x58, 0xCF,
        0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45, 0xF9, 0x02, 0x7F, 0x50, 0x3C, 0x9F, 0xA8,
        0x51, 0xA3, 0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5, 0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2,
        0xCD, 0x0C, 0x13, 0xEC, 0x5F, 0x97, 0x44, 0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73,
        0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A, 0x90, 0x88, 0x46, 0xEE, 0xB8, 0x14, 0xDE, 0x5E, 0x0B, 0xDB,
        0xE0, 0x32, 0x3A, 0x0A, 0x49, 0x06, 0x24, 0x5C, 0xC2, 0xD3, 0xAC, 0x62, 0x91, 0x95, 0xE4, 0x79,
        0xE7, 0xC8, 0x37, 0x6D, 0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A, 0xAE, 0x08,
        0xBA, 0x78, 0x25, 0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F, 0x4B, 0xBD, 0x8B, 0x8A,
        0x70, 0x3E, 0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E, 0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E,
        0xE1, 0xF8, 0x98, 0x11, 0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF,
        0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42, 0x68, 0x41, 0x99, 0x2D, 0x0F, 0xB0, 0x54, 0xBB, 0x16,
    ],
    dtype=np.int32,
)

DEFAULT_KEY_HEX = "2b7e151628aed2a6abf7158809cf4f3c"
DEFAULT_IV_HEX = "000102030405060708090a0b0c0d0e0f"

# Precomputed cryptographic lookup tables
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_IDX = np.arange(256, dtype=np.uint16)
PARITY = np.where((POP[_IDX[:, None] & _IDX[None, :]] & 1) == 0, 1, -1).astype(np.int16)
PARITY_B = PARITY[1:, :].copy()

ACT_B = np.zeros((256, 128), dtype=np.int16)
ACT_A = np.zeros((256, 128), dtype=np.int16)
for _d in range(1, 256):
    ACT_B[_d] = np.flatnonzero(POP[np.arange(1, 256) & _d] & 1)
    ACT_A[_d] = np.flatnonzero(POP[np.arange(256) & _d] & 1)

MASKS = np.arange(1, 256, dtype=np.uint16)
COORD_ROWS = np.flatnonzero(POP[MASKS] == 1)
PAIR_ROWS = np.flatnonzero(POP[MASKS] == 2)

WCF_LUT = np.zeros(257, dtype=np.int64)
for _w in range(4, 257, 4):
    _q = _w // 4
    _wcf_part = math.comb(_q, 10) * 50000 if _q >= 10 else 0
    WCF_LUT[_w] = _wcf_part + (_q ** 6)

TO_BETA = np.arange(256, dtype=np.int32)
TO_SIGNS = np.where(((TO_BETA[:, None] >> np.arange(8)) & 1) == 0, 1, -1).astype(np.int64)
TO_ABS_TERM = np.abs(8 - 2 * POP[TO_BETA].astype(np.int32)).astype(np.float64)

REF_BOUNDS_9 = [
    ("NL", True, 90.0, 112.0, lambda m: float(m["NL"])),
    ("SAC_RMSE", False, 0.0, 0.06, lambda m: float(m["SAC_RMSE"])),
    ("BIC_NL", True, 90.0, 112.0, lambda m: float(m["BIC_NL"])),
    ("BIC_SAC_RMSE", False, 0.0, 0.04, lambda m: float(m["BIC_SAC_RMSE"])),
    ("LAP", False, 0.0625, 0.20, lambda m: float(m["LAP"])),
    ("DAP", False, 4 / 256, 16 / 256, lambda m: float(m["DAP"])),
    ("CompAD_min", True, 4.0, 7.0, lambda m: float(m["CompAD_min"])),
    ("FP_OFP", False, 0.0, 6.0, lambda m: float(m["FP"] + m["OFP"])),
    ("TO", False, 7.70, 8.00, lambda m: float(m["TO"])),
]


def load_experiment_results(results_path: Path) -> dict:
    """Load saved experimental JSON output produced by dcgwo_sbox_aes128.ipynb."""
    if not results_path.exists():
        raise FileNotFoundError(
            f"File hasil eksperimen tidak ditemukan di '{results_path}'. "
            "Pastikan notebook dcgwo_sbox_aes128.ipynb sudah dijalankan dan folder results/ tersedia."
        )
    with results_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if "sboxes" not in data or "sbox_metrics" not in data:
        raise ValueError("Format results/dcgwo_results.json tidak lengkap (hilang key 'sboxes' atau 'sbox_metrics').")
    return data


def compute_inverse_sbox(sbox: np.ndarray) -> np.ndarray:
    """Compute inverse S-Box S^-1 such that inv[sbox[x]] == x."""
    sb = np.asarray(sbox, dtype=np.int32).ravel()
    inv = np.empty(256, dtype=np.int32)
    inv[sb] = np.arange(256, dtype=np.int32)
    return inv


def check_validity(sbox: np.ndarray) -> dict:
    """Verify Bijectivity (256 unique values) and Balance (128 zeros/128 ones per coordinate bit)."""
    sb = np.asarray(sbox, dtype=np.int32).ravel()
    unique_count = int(len(np.unique(sb)))
    in_range = bool(np.all((sb >= 0) & (sb <= 255)))
    bijective = (len(sb) == 256) and (unique_count == 256) and in_range

    bit_counts = []
    for j in range(8):
        ones = int(np.sum((sb >> j) & 1))
        zeros = 256 - ones
        bit_counts.append({"bit": j, "zeros": zeros, "ones": ones, "balanced": (ones == 128)})
    balanced = all(item["balanced"] for item in bit_counts)

    return {
        "bijective": bijective,
        "unique_count": unique_count,
        "balanced": balanced,
        "bit_counts": bit_counts,
        "valid": bool(bijective and balanced),
    }


def full_wht(sbox: np.ndarray) -> np.ndarray:
    return (PARITY_B[:, sbox].astype(np.int32) @ PARITY.T.astype(np.int32)).astype(np.int16)


def component_algebraic_degrees(sbox: np.ndarray) -> np.ndarray:
    anf = (POP[sbox[None, :].astype(np.uint16) & MASKS[:, None]] & 1).astype(np.uint8)
    for i in range(8):
        step = 1 << i
        anf = anf.reshape(255, -1, 2 * step)
        anf[:, :, step:] ^= anf[:, :, :step]
        anf = anf.reshape(255, 256)
    deg_mat = np.where(anf > 0, POP[None, :], 0)
    return deg_mat.max(axis=1).astype(int)


def evaluate_sbox(sbox: np.ndarray) -> dict:
    """Compute all 11 primary cryptographic metrics plus structural dispersion diagnostics."""
    sb = np.asarray(sbox, dtype=np.int32).ravel()
    x = np.arange(256, dtype=np.int32)
    W = full_wht(sb)
    absW = np.abs(W)

    coord_nls = (128 - absW[COORD_ROWS].max(axis=1) // 2).astype(int)
    comp_nls = (128 - absW.max(axis=1) // 2).astype(int)
    nl_mean = float(coord_nls.mean())
    nl_min = int(coord_nls.min())
    nl_max = int(coord_nls.max())
    comp_nl_min = int(comp_nls.min())
    comp_nl_mean = float(comp_nls.mean())

    bits = ((sb[:, None] >> np.arange(8)) & 1).astype(np.uint8)
    sac_matrix = np.zeros((8, 8), dtype=np.float64)
    avalanche = np.zeros((8, 256, 8), dtype=np.uint8)
    for i in range(8):
        diff = bits ^ bits[x ^ (1 << i)]
        avalanche[i] = diff
        sac_matrix[i] = diff.mean(axis=0)
    sac_mean = float(sac_matrix.mean())
    sac_rmse = float(np.sqrt(np.mean((sac_matrix - 0.5) ** 2)))
    sac_max_dev = float(np.max(np.abs(sac_matrix - 0.5)))

    pair_nls = (128 - absW[PAIR_ROWS].max(axis=1) // 2).astype(int)
    bic_nl_mean = float(pair_nls.mean())

    bic_sac_matrix = np.zeros((8, 8), dtype=np.float64)
    bic_sac_vals = []
    for j in range(8):
        for k in range(j + 1, 8):
            val = float((avalanche[:, :, j] ^ avalanche[:, :, k]).mean())
            bic_sac_matrix[j, k] = val
            bic_sac_matrix[k, j] = val
            bic_sac_vals.append(val)
    bic_sac_arr = np.array(bic_sac_vals, dtype=np.float64)
    bic_sac_mean = float(bic_sac_arr.mean())
    bic_sac_rmse = float(np.sqrt(np.mean((bic_sac_arr - 0.5) ** 2)))
    bic_sac_max_dev = float(np.max(np.abs(bic_sac_arr - 0.5)))

    lap = float(absW[:, 1:].max()) / 512.0

    du = 0
    for dx in range(1, 256):
        c = int(np.bincount(sb ^ sb[x ^ dx], minlength=256).max())
        if c > du:
            du = c
    dap = du / 256.0

    sv = (120.0 - nl_mean) + abs(0.5 - sac_mean) + (120.0 - bic_nl_mean) + abs(0.5 - bic_sac_mean)

    comp_ads = component_algebraic_degrees(sb)
    coord_ads = comp_ads[COORD_ROWS].tolist()
    ad_max = int(max(coord_ads))
    ad_min = int(min(coord_ads))
    comp_ad_min = int(comp_ads.min())

    fp = int(np.sum(sb == x))
    ofp = int(np.sum(sb == (x ^ 0xFF)))

    C = np.empty((255, 8), dtype=np.int64)
    for idx_a, a in enumerate(range(1, 256)):
        diff_a = bits ^ bits[x ^ a]
        C[idx_a] = 256 - 2 * diff_a.sum(axis=0, dtype=np.int64)
    inner = np.abs(C @ TO_SIGNS.T).sum(axis=0)
    to_vals = TO_ABS_TERM - inner / (256.0 * 255.0)
    to_val = float(to_vals.max())

    return {
        "NL": nl_mean,
        "NL_min": nl_min,
        "NL_max": nl_max,
        "NL_coords": coord_nls.tolist(),
        "CompNL_min": comp_nl_min,
        "CompNL_mean": comp_nl_mean,
        "SAC": sac_mean,
        "SAC_RMSE": sac_rmse,
        "SAC_max_dev": sac_max_dev,
        "SAC_matrix": sac_matrix.tolist(),
        "BIC_NL": bic_nl_mean,
        "BIC_SAC": bic_sac_mean,
        "BIC_SAC_RMSE": bic_sac_rmse,
        "BIC_SAC_max_dev": bic_sac_max_dev,
        "BIC_SAC_matrix": bic_sac_matrix.tolist(),
        "LAP": lap,
        "DAP": dap,
        "SV": sv,
        "DU": du,
        "AD": ad_max,
        "AD_min": ad_min,
        "AD_coords": coord_ads,
        "CompAD_min": comp_ad_min,
        "FP": fp,
        "OFP": ofp,
        "TO": to_val,
    }


def ref_bounded_topsis(m: dict) -> dict:
    """Compute Reference-Bounded 9-Property TOPSIS score against fixed cryptographic bounds."""
    r = np.empty(len(REF_BOUNDS_9), dtype=np.float64)
    for j, (_, is_benefit, lo, hi, fn) in enumerate(REF_BOUNDS_9):
        v = fn(m)
        s = (v - lo) / (hi - lo) if is_benefit else (hi - v) / (hi - lo)
        r[j] = np.clip(s, 0.0, 1.0)
    d_plus = float(np.sqrt(np.mean((1.0 - r) ** 2)))
    d_minus = float(np.sqrt(np.mean(r ** 2)))
    c = d_minus / max(d_plus + d_minus, 1e-12)
    return {
        "topsis_score": float(c),
        "mean_norm_score": float(r.mean()),
        "d_ideal": d_plus,
        "d_anti_ideal": d_minus,
    }


# ---------------------------------------------------------------------------
# Pure-NumPy Live DCGWO-Logistic Demo Engine (no Numba required on Streamlit Cloud)
# ---------------------------------------------------------------------------

def _chaotic_step(x: float) -> float:
    x = 3.9999 * x * (1.0 - x)
    if x <= 1e-12 or x >= 1.0 - 1e-12:
        x = (x + 0.135792468) % 1.0
    return x


def _chaotic_uniform(x: float) -> tuple[float, float]:
    x = _chaotic_step(x)
    x = _chaotic_step(x)
    x = _chaotic_step(x)
    x = _chaotic_step(x)
    return x, (x * 104729.0) % 1.0


def _wcf_score_and_maxw(W: np.ndarray) -> tuple[int, int]:
    abs_w = np.abs(W[:, 1:])
    max_w = int(abs_w.max())
    wcf = int(WCF_LUT[abs_w].sum())
    return max_w, wcf


def _numpy_wcf_search(
    sbox: np.ndarray,
    W: np.ndarray,
    n_steps: int,
    t_start: float,
    t_end: float,
    plateau_only: bool,
    x_state: float,
) -> tuple[np.ndarray, int, int, float]:
    abs_w = np.abs(W[:, 1:])
    w_hist = np.bincount(abs_w.ravel(), minlength=257).astype(np.int32)
    wcf_cur = int(WCF_LUT[abs_w].sum())
    cur_max_w = 256
    while cur_max_w > 0 and w_hist[cur_max_w] == 0:
        cur_max_w -= 4

    best_s = sbox.copy()
    best_max_w = cur_max_w
    best_wcf = wcf_cur

    log_ratio = math.log(t_end / t_start) if (not plateau_only and t_start > 0.0 and t_end > 0.0) else 0.0

    for step in range(n_steps):
        x_state, u1 = _chaotic_uniform(x_state)
        x1 = int(u1 * 256.0) & 255
        x_state, u2 = _chaotic_uniform(x_state)
        x2 = int(u2 * 256.0) & 255
        if x1 == x2:
            continue

        y1 = int(sbox[x1])
        y2 = int(sbox[x2])
        rows = ACT_B[y1 ^ y2]
        cols = ACT_A[x1 ^ x2]

        sub_w = W[np.ix_(rows, cols)]
        delta = (4 * PARITY_B[rows, y2][:, None]) * PARITY[cols, x1][None, :]
        new_sub = sub_w + delta

        ao = np.abs(sub_w)
        an = np.abs(new_sub)
        dc_wcf = int(WCF_LUT[an].sum() - WCF_LUT[ao].sum())

        accept = False
        if dc_wcf <= 0:
            accept = True
        elif not plateau_only:
            temp = t_start * math.exp(log_ratio * (step / max(n_steps - 1, 1)))
            if dc_wcf < temp * 16.0:
                x_state, ua = _chaotic_uniform(x_state)
                if math.exp(-float(dc_wcf) / temp) > ua:
                    accept = True

        if accept:
            W[np.ix_(rows, cols)] = new_sub
            ao_counts = np.bincount(ao.ravel(), minlength=257)
            an_counts = np.bincount(an.ravel(), minlength=257)
            w_hist += an_counts - ao_counts
            max_an = int(an.max())
            if max_an > cur_max_w:
                cur_max_w = max_an
            while cur_max_w > 0 and w_hist[cur_max_w] == 0:
                cur_max_w -= 4

            sbox[x1] = y2
            sbox[x2] = y1
            wcf_cur += dc_wcf

            if cur_max_w < best_max_w or (cur_max_w == best_max_w and wcf_cur < best_wcf):
                best_max_w = cur_max_w
                best_wcf = wcf_cur
                best_s = sbox.copy()

    return best_s, best_max_w, best_wcf, x_state


def _repair_fp_ofp(sbox: np.ndarray, x_state: float) -> tuple[np.ndarray, float]:
    """Repair fixed points (S(x)==x) and opposite fixed points (S(x)==x^255) via safe 2-swaps."""
    sb = sbox.copy()
    for x1 in range(256):
        if sb[x1] == x1 or sb[x1] == (x1 ^ 0xFF):
            for _ in range(64):
                x_state, u = _chaotic_uniform(x_state)
                x2 = int(u * 256.0) & 255
                if x2 == x1:
                    continue
                y1, y2 = int(sb[x1]), int(sb[x2])
                if y2 != x1 and y2 != (x1 ^ 0xFF) and y1 != x2 and y1 != (x2 ^ 0xFF):
                    sb[x1], sb[x2] = y2, y1
                    break
    return sb, x_state


def run_live_dcgwo_demo(
    seed: float = 0.414213562,
    pack_size: int = 6,
    generations: int = 8,
    alpha_steps: int = 600,
    omega_burst: int = 120,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict:
    """Run an interactive pure-NumPy DCGWO-Logistic construction demo."""
    t0 = time.perf_counter()
    x_state = float(seed)
    for _ in range(500):
        x_state = _chaotic_step(x_state)

    def _perm256(xs: float) -> tuple[np.ndarray, float]:
        seq = np.empty(256, dtype=np.float64)
        for idx in range(256):
            xs = _chaotic_step(xs)
            seq[idx] = xs
        return np.argsort(seq).astype(np.int32), xs

    pack = []
    for _ in range(pack_size):
        p, x_state = _perm256(x_state)
        pack.append(p)
    raw_baseline = pack[0].copy()

    Ws = [full_wht(w) for w in pack]
    ranks = [_wcf_score_and_maxw(W) for W in Ws]
    order = sorted(range(pack_size), key=lambda i: ranks[i])
    pack = [pack[i] for i in order]
    Ws = [Ws[i] for i in order]
    ranks = [ranks[i] for i in order]

    best_s = pack[0].copy()
    best_rank = ranks[0]
    history = []

    for t in range(generations):
        if progress_callback:
            progress_callback(t, generations, f"Generasi {t + 1}/{generations}: Encircling & Leader Attacking...")
        a = 2.0 * (1.0 - t / float(generations))

        for i in range(3, pack_size):
            x_state = _chaotic_step(x_state)
            c1 = x_state
            x_state = _chaotic_step(x_state)
            c2 = x_state
            A = 2.0 * a * c1 - a
            cand = pack[i].copy()
            if abs(A) < 1.0:
                leader = pack[0] if c2 < 0.50 else (pack[1] if c2 < 0.80 else pack[2])
                frac = float(np.clip(abs(A) * 0.22, 0.02, 0.22))
                pos = np.empty(256, dtype=np.int32)
                pos[cand] = np.arange(256, dtype=np.int32)
                swaps_needed = max(1, int(round(frac * 256)))
                done = 0
                for idx_x in range(256):
                    if done >= swaps_needed:
                        break
                    if cand[idx_x] != leader[idx_x]:
                        target = int(leader[idx_x])
                        j = int(pos[target])
                        old_v = int(cand[idx_x])
                        cand[idx_x], cand[j] = cand[j], cand[idx_x]
                        pos[target] = idx_x
                        pos[old_v] = j
                        done += 1
            else:
                n_jump = max(2, int(math.ceil(3.0 * abs(A))))
                for _ in range(n_jump):
                    x_state, u1 = _chaotic_uniform(x_state)
                    x_state, u2 = _chaotic_uniform(x_state)
                    i1, i2 = int(u1 * 256) & 255, int(u2 * 256) & 255
                    cand[i1], cand[i2] = cand[i2], cand[i1]

            W_cand = full_wht(cand)
            cand_opt, mw_c, wcf_c, x_state = _numpy_wcf_search(
                cand, W_cand, omega_burst, 20.0, 1.0, True, x_state
            )
            pack[i] = cand_opt
            Ws[i] = full_wht(cand_opt)
            ranks[i] = (mw_c, wcf_c)

        order = sorted(range(pack_size), key=lambda i: ranks[i])
        pack = [pack[i] for i in order]
        Ws = [Ws[i] for i in order]
        ranks = [ranks[i] for i in order]

        plateau_only = t >= max(2, generations // 3)
        t_hi = max(50000.0, 3.0e6 * (0.55 ** t))
        t_lo = max(5000.0, t_hi * 0.1)
        for l_idx in range(min(3, pack_size)):
            steps_l = alpha_steps if l_idx == 0 else max(40, alpha_steps // 3)
            ls, mw_l, wcf_l, x_state = _numpy_wcf_search(
                pack[l_idx], Ws[l_idx], steps_l, t_hi, t_lo, plateau_only, x_state
            )
            ranks[l_idx] = _wcf_score_and_maxw(Ws[l_idx])
            if (mw_l, wcf_l) < best_rank:
                best_rank = (mw_l, wcf_l)
                best_s = ls.copy()

        order = sorted(range(pack_size), key=lambda i: ranks[i])
        pack = [pack[i] for i in order]
        Ws = [Ws[i] for i in order]
        ranks = [ranks[i] for i in order]

        Wb = full_wht(best_s)
        abs_wb = np.abs(Wb)
        history.append(
            {
                "gen": t + 1,
                "best_comp_nl_min": int(128 - best_rank[0] // 2),
                "best_nl_mean": float((128 - abs_wb[COORD_ROWS].max(axis=1) // 2).mean()),
                "best_bic_nl": float((128 - abs_wb[PAIR_ROWS].max(axis=1) // 2).mean()),
                "best_wcf_cost": int(best_rank[1]),
            }
        )

    best_s, x_state = _repair_fp_ofp(best_s, x_state)
    if progress_callback:
        progress_callback(generations, generations, "Evaluasi metrik selesai.")

    elapsed = time.perf_counter() - t0
    metrics = evaluate_sbox(best_s)
    raw_metrics = evaluate_sbox(raw_baseline)
    return {
        "seed": seed,
        "sbox": best_s,
        "inv_sbox": compute_inverse_sbox(best_s),
        "raw_baseline": raw_baseline,
        "history": history,
        "elapsed_sec": elapsed,
        "metrics": metrics,
        "raw_metrics": raw_metrics,
        "topsis": ref_bounded_topsis(metrics),
        "raw_topsis": ref_bounded_topsis(raw_metrics),
        "validity": check_validity(best_s),
    }


# ---------------------------------------------------------------------------
# Modified AES-128 (CBC & ECB Modes) with 32-Bit T-Tables
# ---------------------------------------------------------------------------

def _gmul(a: int, b: int) -> int:
    p = 0
    for _ in range(8):
        if b & 1:
            p ^= a
        hi = a & 0x80
        a = (a << 1) & 0xFF
        if hi:
            a ^= 0x1B
        b >>= 1
    return p


_MUL2 = [_gmul(i, 2) for i in range(256)]
_MUL3 = [_gmul(i, 3) for i in range(256)]
_MUL9 = [_gmul(i, 9) for i in range(256)]
_MUL11 = [_gmul(i, 11) for i in range(256)]
_MUL13 = [_gmul(i, 13) for i in range(256)]
_MUL14 = [_gmul(i, 14) for i in range(256)]
_RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]


def parse_hex_128bit(hex_str: str, label: str = "Key") -> bytes:
    """Validate and parse a 32-character hex string (16 bytes / 128-bit)."""
    cleaned = hex_str.strip().replace(" ", "").replace("0x", "").replace("0X", "")
    if len(cleaned) != 32:
        raise ValueError(f"{label} harus tepat 32 karakter heksadesimal (128-bit). Saat ini: {len(cleaned)} karakter.")
    try:
        return bytes.fromhex(cleaned)
    except ValueError as exc:
        raise ValueError(f"{label} mengandung karakter bukan heksadesimal (hanya 0-9, a-f).") from exc


class CustomAES128:
    """Exact AES-128 cipher (CBC and ECB) accepting any valid 8-bit S-Box."""

    def __init__(self, sbox: np.ndarray | list[int]):
        sb = [int(v) for v in np.asarray(sbox).ravel()]
        if len(sb) != 256 or len(set(sb)) != 256:
            raise ValueError("S-Box harus berisi 256 nilai unik (0..255).")
        inv = [0] * 256
        for i, v in enumerate(sb):
            inv[v] = i
        self.sbox = sb
        self.inv_sbox = inv

        self.Te0 = [((_MUL2[sb[i]] << 24) | (sb[i] << 16) | (sb[i] << 8) | _MUL3[sb[i]]) for i in range(256)]
        self.Te1 = [((_MUL3[sb[i]] << 24) | (_MUL2[sb[i]] << 16) | (sb[i] << 8) | sb[i]) for i in range(256)]
        self.Te2 = [((sb[i] << 24) | (_MUL3[sb[i]] << 16) | (_MUL2[sb[i]] << 8) | sb[i]) for i in range(256)]
        self.Te3 = [((sb[i] << 24) | (sb[i] << 16) | (_MUL3[sb[i]] << 8) | _MUL2[sb[i]]) for i in range(256)]

        self.inv_np = np.array(inv, dtype=np.uint8)
        self.Td0 = np.array([((_MUL14[inv[i]] << 24) | (_MUL9[inv[i]] << 16) | (_MUL13[inv[i]] << 8) | _MUL11[inv[i]]) for i in range(256)], dtype=np.uint32)
        self.Td1 = np.array([((_MUL11[inv[i]] << 24) | (_MUL14[inv[i]] << 16) | (_MUL9[inv[i]] << 8) | _MUL13[inv[i]]) for i in range(256)], dtype=np.uint32)
        self.Td2 = np.array([((_MUL13[inv[i]] << 24) | (_MUL11[inv[i]] << 16) | (_MUL14[inv[i]] << 8) | _MUL9[inv[i]]) for i in range(256)], dtype=np.uint32)
        self.Td3 = np.array([((_MUL9[inv[i]] << 24) | (_MUL13[inv[i]] << 16) | (_MUL11[inv[i]] << 8) | _MUL14[inv[i]]) for i in range(256)], dtype=np.uint32)

    def _expand_key(self, key: bytes) -> list[int]:
        if len(key) != 16:
            raise ValueError("Kunci AES-128 harus tepat 16 byte.")
        sb = self.sbox
        w = [int.from_bytes(key[i : i + 4], "big") for i in range(0, 16, 4)]
        for i in range(4, 44):
            temp = w[i - 1]
            if i % 4 == 0:
                temp = (
                    (sb[(temp >> 16) & 0xFF] << 24)
                    | (sb[(temp >> 8) & 0xFF] << 16)
                    | (sb[temp & 0xFF] << 8)
                    | sb[(temp >> 24) & 0xFF]
                ) ^ (_RCON[i // 4 - 1] << 24)
            w.append(w[i - 4] ^ temp)
        return w

    @staticmethod
    def _inv_mix_word(word: int) -> int:
        b0, b1, b2, b3 = (word >> 24) & 0xFF, (word >> 16) & 0xFF, (word >> 8) & 0xFF, word & 0xFF
        r0 = _MUL14[b0] ^ _MUL11[b1] ^ _MUL13[b2] ^ _MUL9[b3]
        r1 = _MUL9[b0] ^ _MUL14[b1] ^ _MUL11[b2] ^ _MUL13[b3]
        r2 = _MUL13[b0] ^ _MUL9[b1] ^ _MUL14[b2] ^ _MUL11[b3]
        r3 = _MUL11[b0] ^ _MUL13[b1] ^ _MUL9[b2] ^ _MUL14[b3]
        return (r0 << 24) | (r1 << 16) | (r2 << 8) | r3

    def _decrypt_round_keys(self, rk: list[int]) -> np.ndarray:
        drk = [0] * 44
        drk[0:4] = rk[40:44]
        for r in range(1, 10):
            for c in range(4):
                drk[r * 4 + c] = self._inv_mix_word(rk[(10 - r) * 4 + c])
        drk[40:44] = rk[0:4]
        return np.array(drk, dtype=np.uint32)

    def encrypt_cbc(self, data: bytes, key: bytes, iv: bytes) -> bytes:
        if len(iv) != 16:
            raise ValueError("IV AES-128 harus tepat 16 byte.")
        pad_len = 16 - (len(data) % 16)
        padded = data + bytes([pad_len]) * pad_len
        rk = self._expand_key(key)
        Te0, Te1, Te2, Te3, sb = self.Te0, self.Te1, self.Te2, self.Te3, self.sbox

        words = np.frombuffer(padded, dtype=">u4").tolist()
        iv_w = np.frombuffer(iv, dtype=">u4").tolist()
        p0, p1, p2, p3 = iv_w[0], iv_w[1], iv_w[2], iv_w[3]
        out = [0] * len(words)
        rk0, rk1, rk2, rk3 = rk[0], rk[1], rk[2], rk[3]
        rk40, rk41, rk42, rk43 = rk[40], rk[41], rk[42], rk[43]

        for idx in range(0, len(words), 4):
            s0 = words[idx] ^ p0 ^ rk0
            s1 = words[idx + 1] ^ p1 ^ rk1
            s2 = words[idx + 2] ^ p2 ^ rk2
            s3 = words[idx + 3] ^ p3 ^ rk3
            for k in range(4, 40, 4):
                t0 = Te0[(s0 >> 24) & 0xFF] ^ Te1[(s1 >> 16) & 0xFF] ^ Te2[(s2 >> 8) & 0xFF] ^ Te3[s3 & 0xFF] ^ rk[k]
                t1 = Te0[(s1 >> 24) & 0xFF] ^ Te1[(s2 >> 16) & 0xFF] ^ Te2[(s3 >> 8) & 0xFF] ^ Te3[s0 & 0xFF] ^ rk[k + 1]
                t2 = Te0[(s2 >> 24) & 0xFF] ^ Te1[(s3 >> 16) & 0xFF] ^ Te2[(s0 >> 8) & 0xFF] ^ Te3[s1 & 0xFF] ^ rk[k + 2]
                t3 = Te0[(s3 >> 24) & 0xFF] ^ Te1[(s0 >> 16) & 0xFF] ^ Te2[(s1 >> 8) & 0xFF] ^ Te3[s2 & 0xFF] ^ rk[k + 3]
                s0, s1, s2, s3 = t0, t1, t2, t3
            p0 = ((sb[(s0 >> 24) & 0xFF] << 24) | (sb[(s1 >> 16) & 0xFF] << 16) | (sb[(s2 >> 8) & 0xFF] << 8) | sb[s3 & 0xFF]) ^ rk40
            p1 = ((sb[(s1 >> 24) & 0xFF] << 24) | (sb[(s2 >> 16) & 0xFF] << 16) | (sb[(s3 >> 8) & 0xFF] << 8) | sb[s0 & 0xFF]) ^ rk41
            p2 = ((sb[(s2 >> 24) & 0xFF] << 24) | (sb[(s3 >> 16) & 0xFF] << 16) | (sb[(s0 >> 8) & 0xFF] << 8) | sb[s1 & 0xFF]) ^ rk42
            p3 = ((sb[(s3 >> 24) & 0xFF] << 24) | (sb[(s0 >> 16) & 0xFF] << 16) | (sb[(s1 >> 8) & 0xFF] << 8) | sb[s2 & 0xFF]) ^ rk43
            out[idx], out[idx + 1], out[idx + 2], out[idx + 3] = p0, p1, p2, p3

        return np.array(out, dtype=">u4").tobytes()

    def decrypt_cbc(self, ct: bytes, key: bytes, iv: bytes) -> bytes:
        if len(iv) != 16:
            raise ValueError("IV AES-128 harus tepat 16 byte.")
        drk_u32 = self._decrypt_round_keys(self._expand_key(key))
        C = np.frombuffer(ct, dtype=">u4").astype(np.uint32).reshape(-1, 4)
        s0 = C[:, 0] ^ drk_u32[0]
        s1 = C[:, 1] ^ drk_u32[1]
        s2 = C[:, 2] ^ drk_u32[2]
        s3 = C[:, 3] ^ drk_u32[3]
        Td0, Td1, Td2, Td3, inv = self.Td0, self.Td1, self.Td2, self.Td3, self.inv_np

        for r in range(1, 10):
            k = r * 4
            t0 = Td0[(s0 >> 24) & 0xFF] ^ Td1[(s3 >> 16) & 0xFF] ^ Td2[(s2 >> 8) & 0xFF] ^ Td3[s1 & 0xFF] ^ drk_u32[k]
            t1 = Td0[(s1 >> 24) & 0xFF] ^ Td1[(s0 >> 16) & 0xFF] ^ Td2[(s3 >> 8) & 0xFF] ^ Td3[s2 & 0xFF] ^ drk_u32[k + 1]
            t2 = Td0[(s2 >> 24) & 0xFF] ^ Td1[(s1 >> 16) & 0xFF] ^ Td2[(s0 >> 8) & 0xFF] ^ Td3[s3 & 0xFF] ^ drk_u32[k + 2]
            t3 = Td0[(s3 >> 24) & 0xFF] ^ Td1[(s2 >> 16) & 0xFF] ^ Td2[(s1 >> 8) & 0xFF] ^ Td3[s0 & 0xFF] ^ drk_u32[k + 3]
            s0, s1, s2, s3 = t0, t1, t2, t3

        p0 = ((inv[(s0 >> 24) & 0xFF].astype(np.uint32) << 24) | (inv[(s3 >> 16) & 0xFF].astype(np.uint32) << 16) | (inv[(s2 >> 8) & 0xFF].astype(np.uint32) << 8) | inv[s1 & 0xFF].astype(np.uint32)) ^ drk_u32[40]
        p1 = ((inv[(s1 >> 24) & 0xFF].astype(np.uint32) << 24) | (inv[(s0 >> 16) & 0xFF].astype(np.uint32) << 16) | (inv[(s3 >> 8) & 0xFF].astype(np.uint32) << 8) | inv[s2 & 0xFF].astype(np.uint32)) ^ drk_u32[41]
        p2 = ((inv[(s2 >> 24) & 0xFF].astype(np.uint32) << 24) | (inv[(s1 >> 16) & 0xFF].astype(np.uint32) << 16) | (inv[(s0 >> 8) & 0xFF].astype(np.uint32) << 8) | inv[s3 & 0xFF].astype(np.uint32)) ^ drk_u32[42]
        p3 = ((inv[(s3 >> 24) & 0xFF].astype(np.uint32) << 24) | (inv[(s2 >> 16) & 0xFF].astype(np.uint32) << 16) | (inv[(s1 >> 8) & 0xFF].astype(np.uint32) << 8) | inv[s0 & 0xFF].astype(np.uint32)) ^ drk_u32[43]

        P = np.stack([p0, p1, p2, p3], axis=1)
        prev = np.empty_like(C)
        prev[0] = np.frombuffer(iv, dtype=">u4").astype(np.uint32)
        prev[1:] = C[:-1]
        P ^= prev
        raw = P.astype(">u4").tobytes()
        pad_len = raw[-1]
        if pad_len < 1 or pad_len > 16 or raw[-pad_len:] != bytes([pad_len]) * pad_len:
            raise ValueError("PKCS#7 padding tidak valid saat dekripsi.")
        return raw[:-pad_len]

    def encrypt_ecb(self, data: bytes, key: bytes) -> bytes:
        pad_len = 16 - (len(data) % 16)
        padded = data + bytes([pad_len]) * pad_len
        rk = self._expand_key(key)
        Te0 = np.array(self.Te0, dtype=np.uint32)
        Te1 = np.array(self.Te1, dtype=np.uint32)
        Te2 = np.array(self.Te2, dtype=np.uint32)
        Te3 = np.array(self.Te3, dtype=np.uint32)
        sb = np.array(self.sbox, dtype=np.uint32)
        rk_u32 = np.array(rk, dtype=np.uint32)

        P = np.frombuffer(padded, dtype=">u4").astype(np.uint32).reshape(-1, 4)
        s0 = P[:, 0] ^ rk_u32[0]
        s1 = P[:, 1] ^ rk_u32[1]
        s2 = P[:, 2] ^ rk_u32[2]
        s3 = P[:, 3] ^ rk_u32[3]

        for k in range(4, 40, 4):
            t0 = Te0[(s0 >> 24) & 0xFF] ^ Te1[(s1 >> 16) & 0xFF] ^ Te2[(s2 >> 8) & 0xFF] ^ Te3[s3 & 0xFF] ^ rk_u32[k]
            t1 = Te0[(s1 >> 24) & 0xFF] ^ Te1[(s2 >> 16) & 0xFF] ^ Te2[(s3 >> 8) & 0xFF] ^ Te3[s0 & 0xFF] ^ rk_u32[k + 1]
            t2 = Te0[(s2 >> 24) & 0xFF] ^ Te1[(s3 >> 16) & 0xFF] ^ Te2[(s0 >> 8) & 0xFF] ^ Te3[s1 & 0xFF] ^ rk_u32[k + 2]
            t3 = Te0[(s3 >> 24) & 0xFF] ^ Te1[(s0 >> 16) & 0xFF] ^ Te2[(s1 >> 8) & 0xFF] ^ Te3[s2 & 0xFF] ^ rk_u32[k + 3]
            s0, s1, s2, s3 = t0, t1, t2, t3

        c0 = ((sb[(s0 >> 24) & 0xFF] << 24) | (sb[(s1 >> 16) & 0xFF] << 16) | (sb[(s2 >> 8) & 0xFF] << 8) | sb[s3 & 0xFF]) ^ rk_u32[40]
        c1 = ((sb[(s1 >> 24) & 0xFF] << 24) | (sb[(s2 >> 16) & 0xFF] << 16) | (sb[(s3 >> 8) & 0xFF] << 8) | sb[s0 & 0xFF]) ^ rk_u32[41]
        c2 = ((sb[(s2 >> 24) & 0xFF] << 24) | (sb[(s3 >> 16) & 0xFF] << 16) | (sb[(s0 >> 8) & 0xFF] << 8) | sb[s1 & 0xFF]) ^ rk_u32[42]
        c3 = ((sb[(s3 >> 24) & 0xFF] << 24) | (sb[(s0 >> 16) & 0xFF] << 16) | (sb[(s1 >> 8) & 0xFF] << 8) | sb[s2 & 0xFF]) ^ rk_u32[43]
        return np.stack([c0, c1, c2, c3], axis=1).astype(">u4").tobytes()

    def decrypt_ecb(self, ct: bytes, key: bytes) -> bytes:
        drk_u32 = self._decrypt_round_keys(self._expand_key(key))
        C = np.frombuffer(ct, dtype=">u4").astype(np.uint32).reshape(-1, 4)
        s0 = C[:, 0] ^ drk_u32[0]
        s1 = C[:, 1] ^ drk_u32[1]
        s2 = C[:, 2] ^ drk_u32[2]
        s3 = C[:, 3] ^ drk_u32[3]
        Td0, Td1, Td2, Td3, inv = self.Td0, self.Td1, self.Td2, self.Td3, self.inv_np

        for r in range(1, 10):
            k = r * 4
            t0 = Td0[(s0 >> 24) & 0xFF] ^ Td1[(s3 >> 16) & 0xFF] ^ Td2[(s2 >> 8) & 0xFF] ^ Td3[s1 & 0xFF] ^ drk_u32[k]
            t1 = Td0[(s1 >> 24) & 0xFF] ^ Td1[(s0 >> 16) & 0xFF] ^ Td2[(s3 >> 8) & 0xFF] ^ Td3[s2 & 0xFF] ^ drk_u32[k + 1]
            t2 = Td0[(s2 >> 24) & 0xFF] ^ Td1[(s1 >> 16) & 0xFF] ^ Td2[(s0 >> 8) & 0xFF] ^ Td3[s3 & 0xFF] ^ drk_u32[k + 2]
            t3 = Td0[(s3 >> 24) & 0xFF] ^ Td1[(s2 >> 16) & 0xFF] ^ Td2[(s1 >> 8) & 0xFF] ^ Td3[s0 & 0xFF] ^ drk_u32[k + 3]
            s0, s1, s2, s3 = t0, t1, t2, t3

        p0 = ((inv[(s0 >> 24) & 0xFF].astype(np.uint32) << 24) | (inv[(s3 >> 16) & 0xFF].astype(np.uint32) << 16) | (inv[(s2 >> 8) & 0xFF].astype(np.uint32) << 8) | inv[s1 & 0xFF].astype(np.uint32)) ^ drk_u32[40]
        p1 = ((inv[(s1 >> 24) & 0xFF].astype(np.uint32) << 24) | (inv[(s0 >> 16) & 0xFF].astype(np.uint32) << 16) | (inv[(s3 >> 8) & 0xFF].astype(np.uint32) << 8) | inv[s2 & 0xFF].astype(np.uint32)) ^ drk_u32[41]
        p2 = ((inv[(s2 >> 24) & 0xFF].astype(np.uint32) << 24) | (inv[(s1 >> 16) & 0xFF].astype(np.uint32) << 16) | (inv[(s0 >> 8) & 0xFF].astype(np.uint32) << 8) | inv[s3 & 0xFF].astype(np.uint32)) ^ drk_u32[42]
        p3 = ((inv[(s3 >> 24) & 0xFF].astype(np.uint32) << 24) | (inv[(s2 >> 16) & 0xFF].astype(np.uint32) << 16) | (inv[(s1 >> 8) & 0xFF].astype(np.uint32) << 8) | inv[s0 & 0xFF].astype(np.uint32)) ^ drk_u32[43]

        raw = np.stack([p0, p1, p2, p3], axis=1).astype(">u4").tobytes()
        pad_len = raw[-1]
        if pad_len < 1 or pad_len > 16 or raw[-pad_len:] != bytes([pad_len]) * pad_len:
            raise ValueError("PKCS#7 padding tidak valid saat dekripsi.")
        return raw[:-pad_len]


def shannon_entropy(arr: np.ndarray) -> float:
    counts = np.bincount(arr.ravel(), minlength=256).astype(np.float64)
    probs = counts[counts > 0] / arr.size
    return float(-np.sum(probs * np.log2(probs)))


def npcr_uaci(c1: np.ndarray, c2: np.ndarray) -> tuple[float, float]:
    a = c1.astype(np.int32)
    b = c2.astype(np.int32)
    npcr = float(np.mean(a != b) * 100.0)
    uaci = float(np.mean(np.abs(a - b) / 255.0) * 100.0)
    return npcr, uaci


def eval_image_cipher(
    sbox: np.ndarray | list[int],
    img_arr: np.ndarray,
    key: bytes,
    iv: bytes,
    mode: str = "CBC",
) -> dict:
    """Encrypt, decrypt, and measure Entropy, NPCR, UACI, and lossless MSE for an image."""
    cipher = CustomAES128(sbox)
    raw_bytes = img_arr.tobytes()
    n_bytes = len(raw_bytes)
    mode_upper = mode.upper()

    def _enc(payload: bytes, k: bytes) -> bytes:
        if mode_upper == "CBC":
            return cipher.encrypt_cbc(payload, k, iv)
        if mode_upper == "ECB":
            return cipher.encrypt_ecb(payload, k)
        raise ValueError(f"Mode enkripsi '{mode}' tidak didukung. Gunakan CBC atau ECB.")

    def _dec(ct: bytes, k: bytes) -> bytes:
        if mode_upper == "CBC":
            return cipher.decrypt_cbc(ct, k, iv)
        return cipher.decrypt_ecb(ct, k)

    t0 = time.perf_counter()
    ct_bytes = _enc(raw_bytes, key)
    enc_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    dec_bytes = _dec(ct_bytes, key)
    dec_time = time.perf_counter() - t1

    cipher_img = np.frombuffer(ct_bytes[:n_bytes], dtype=np.uint8).reshape(img_arr.shape)
    dec_img = np.frombuffer(dec_bytes, dtype=np.uint8).reshape(img_arr.shape)

    mse = float(np.mean((img_arr.astype(np.float64) - dec_img.astype(np.float64)) ** 2))
    lossless = bool((mse == 0.0) and np.array_equal(img_arr, dec_img))

    img_flip0 = img_arr.copy()
    img_flip0.ravel()[0] ^= 1
    ct_pt0 = _enc(img_flip0.tobytes(), key)
    cipher_pt0 = np.frombuffer(ct_pt0[:n_bytes], dtype=np.uint8).reshape(img_arr.shape)
    npcr_pt0, uaci_pt0 = npcr_uaci(cipher_img, cipher_pt0)

    img_flip_mid = img_arr.copy()
    img_flip_mid.ravel()[img_flip_mid.size // 2] ^= 1
    ct_pt_mid = _enc(img_flip_mid.tobytes(), key)
    cipher_pt_mid = np.frombuffer(ct_pt_mid[:n_bytes], dtype=np.uint8).reshape(img_arr.shape)
    npcr_pt_mid, uaci_pt_mid = npcr_uaci(cipher_img, cipher_pt_mid)

    key_flip = bytearray(key)
    key_flip[-1] ^= 1
    ct_key = _enc(raw_bytes, bytes(key_flip))
    cipher_key = np.frombuffer(ct_key[:n_bytes], dtype=np.uint8).reshape(img_arr.shape)
    npcr_key, uaci_key = npcr_uaci(cipher_img, cipher_key)

    return {
        "mode": mode_upper,
        "plain_entropy": shannon_entropy(img_arr),
        "cipher_entropy": shannon_entropy(cipher_img),
        "npcr_pt_first": npcr_pt0,
        "uaci_pt_first": uaci_pt0,
        "npcr_pt_center": npcr_pt_mid,
        "uaci_pt_center": uaci_pt_mid,
        "npcr_key": npcr_key,
        "uaci_key": uaci_key,
        "mse": mse,
        "lossless": lossless,
        "enc_sec": enc_time,
        "dec_sec": dec_time,
        "cipher_img": cipher_img,
        "dec_img": dec_img,
    }
