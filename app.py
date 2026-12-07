"""Streamlit application for DCGWO-Logistic S-Box construction and AES-128 image encryption."""

from __future__ import annotations

import io
import json
import secrets
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.crypto_core import (
    AES_SBOX,
    DEFAULT_IV_HEX,
    DEFAULT_KEY_HEX,
    check_validity,
    compute_inverse_sbox,
    eval_image_cipher,
    evaluate_sbox,
    load_experiment_results,
    parse_hex_128bit,
    ref_bounded_topsis,
    run_live_dcgwo_demo,
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_JSON = BASE_DIR / "results" / "dcgwo_results.json"
SAMPLES_DIR = BASE_DIR / "samples"
RESULTS_DIR = BASE_DIR / "results"

# Editorial minimalist palette (verified WCAG AA >= 4.5:1)
INK = "#111827"
MUTED = "#4B5563"
BG_PAPER = "#FAF9F6"
BG_SURFACE = "#F1F4F8"
ACCENT = "#1E40AF"
BENCHMARK_RED = "#991B1B"
BASELINE_SLATE = "#64748B"

st.set_page_config(
    page_title="DCGWO-Logistic S-Box & AES-128",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Minimal CSS for typography rhythm, readable measure, accessible focus, and mobile tap targets
st.markdown(
    f"""
    <style>
    .block-container {{
        max-width: 1140px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }}
    h1, h2, h3 {{
        color: {INK};
        letter-spacing: -0.015em;
    }}
    p, li {{
        color: {INK};
        line-height: 1.6;
    }}
    .app-subtitle {{
        color: {MUTED};
        font-size: 1.02rem;
        margin-top: -0.4rem;
        margin-bottom: 1.5rem;
        max-width: 68ch;
    }}
    .section-note {{
        color: {MUTED};
        font-size: 0.92rem;
        margin-bottom: 1rem;
        max-width: 72ch;
    }}
    .summary-strip {{
        background-color: {BG_SURFACE};
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 1rem 1.25rem;
        margin-bottom: 1.5rem;
    }}
    button, [role="tab"], input, select, textarea {{
        cursor: pointer;
    }}
    input[type="text"], input[type="number"], textarea {{
        cursor: text;
    }}
    button:focus-visible,
    [role="tab"]:focus-visible,
    input:focus-visible,
    select:focus-visible,
    textarea:focus-visible {{
        outline: 2px solid {ACCENT} !important;
        outline-offset: 2px !important;
    }}
    .stButton > button, .stDownloadButton > button {{
        min-height: 44px;
        border-radius: 6px;
        font-weight: 500;
    }}
    .stTabs [data-baseweb="tab"] {{
        min-height: 44px;
        padding-left: 1rem;
        padding-right: 1rem;
        font-weight: 500;
    }}
    @media (prefers-reduced-motion: reduce) {{
        * {{
            transition: none !important;
            animation: none !important;
        }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_experiment_data() -> dict:
    return load_experiment_results(RESULTS_JSON)


@st.cache_data(show_spinner=False)
def list_sample_images() -> list[str]:
    if not SAMPLES_DIR.exists():
        return []
    return sorted(p.name for p in SAMPLES_DIR.iterdir() if p.is_file())


def format_sbox_dataframe(sbox: list[int] | np.ndarray, fmt: str) -> pd.DataFrame:
    arr = np.asarray(sbox, dtype=np.int32).reshape(16, 16)
    headers = [f"{c:02X}" for c in range(16)]
    rows = [f"0x{r:X}_" for r in range(16)]
    if fmt == "Hexadecimal":
        formatted = [[f"{val:02X}" for val in row] for row in arr]
    else:
        formatted = [[f"{val:3d}" for val in row] for row in arr]
    return pd.DataFrame(formatted, index=rows, columns=headers)


def sbox_to_csv_bytes(sbox: list[int] | np.ndarray) -> bytes:
    arr = np.asarray(sbox, dtype=np.int32).reshape(16, 16)
    buf = io.StringIO()
    for row in arr:
        buf.write(",".join(str(int(v)) for v in row) + "\n")
    return buf.getvalue().encode("utf-8")


def image_to_png_bytes(img_arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img_arr).save(buf, format="PNG")
    return buf.getvalue()


def plot_live_convergence(history: list[dict]) -> plt.Figure:
    gens = [h["gen"] for h in history]
    nl_vals = [h["best_nl_mean"] for h in history]
    comp_vals = [h["best_comp_nl_min"] for h in history]
    wcf_vals = [h["best_wcf_cost"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), facecolor=BG_PAPER)
    for ax in axes:
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.25, color="#94A3B8")
        ax.tick_params(colors=INK, labelsize=9)

    axes[0].plot(gens, nl_vals, "o-", color=ACCENT, lw=2, label="Coordinate NL (mean)")
    axes[0].plot(gens, comp_vals, "s--", color="#0F766E", lw=1.8, label="CompNL_min (255 masks)")
    axes[0].axhline(112, ls=":", color=BENCHMARK_RED, lw=1.4, label="AES-128 (112)")
    axes[0].set_title("Perkembangan Nonlinearity per Generasi", color=INK, fontsize=10.5, pad=8)
    axes[0].set_xlabel("Generasi", color=INK, fontsize=9.5)
    axes[0].set_ylabel("Nonlinearity", color=INK, fontsize=9.5)
    axes[0].legend(fontsize=8.5, frameon=True)

    axes[1].plot(gens, wcf_vals, "o-", color=ACCENT, lw=2)
    axes[1].set_yscale("log")
    axes[1].set_title("Penurunan Walsh Cost Function (Skala Log)", color=INK, fontsize=10.5, pad=8)
    axes[1].set_xlabel("Generasi", color=INK, fontsize=9.5)
    axes[1].set_ylabel("WCF Cost", color=INK, fontsize=9.5)

    plt.tight_layout()
    return fig


def plot_sac_heatmaps(sac_dcgwo: list[list[float]], sac_aes: list[list[float]], rmse_dcgwo: float, rmse_aes: float) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), facecolor=BG_PAPER)
    items = [
        (f"DCGWO-Logistic SAC (RMSE = {rmse_dcgwo:.5f})", np.array(sac_dcgwo, dtype=float)),
        (f"Standard AES-128 SAC (RMSE = {rmse_aes:.5f})", np.array(sac_aes, dtype=float)),
    ]
    for ax, (title, mat) in zip(axes, items):
        im = ax.imshow(mat, vmin=0.40, vmax=0.60, cmap="RdBu_r")
        ax.set_title(title, color=INK, fontsize=10, pad=8)
        ax.set_xlabel("Output Bit j", color=INK, fontsize=9)
        ax.set_ylabel("Input Bit i", color=INK, fontsize=9)
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.tick_params(colors=INK, labelsize=8.5)
        for i in range(8):
            for j in range(8):
                val = mat[i, j]
                txt_col = "#FFFFFF" if abs(val - 0.5) > 0.065 else INK
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color=txt_col)
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8, colors=INK)
    plt.tight_layout()
    return fig


def plot_topsis_comparison(data: dict) -> plt.Figure:
    s5 = data["summary_5seed_mean_std"]
    ref_t = data["ref_bounded_topsis_9"]
    labels = [
        "Raw-Logistic\n(Rata-rata 5 Seed)",
        "DCGWO-Logistic\n(Rata-rata 5 Seed)",
        "DCGWO-Logistic\n(Seed Terbaik)",
        "AES-128 S-Box\n(Benchmark)",
    ]
    means = [
        s5["Raw-Logistic"]["TOPSIS"]["mean"],
        s5["DCGWO-Logistic"]["TOPSIS"]["mean"],
        ref_t["DCGWO-Logistic"]["topsis_score"],
        ref_t["AES-128 S-Box"]["topsis_score"],
    ]
    stds = [
        s5["Raw-Logistic"]["TOPSIS"]["std"],
        s5["DCGWO-Logistic"]["TOPSIS"]["std"],
        0.0,
        0.0,
    ]
    colors = [BASELINE_SLATE, "#3B82F6", ACCENT, BENCHMARK_RED]

    fig, ax = plt.subplots(figsize=(8.6, 3.6), facecolor=BG_PAPER)
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, color="#94A3B8")

    bars = ax.bar(labels, means, yerr=stds, capsize=5, color=colors, width=0.52, edgecolor="white")
    for bar, mu, sd in zip(bars, means, stds):
        txt = f"{mu:.4f} +/- {sd:.4f}" if sd > 0 else f"{mu:.4f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mu + sd + 0.02,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=INK,
        )
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Skor Ref-TOPSIS (0 sampai 1)", color=INK, fontsize=9.5)
    ax.set_title("Perbandingan Skor Gabungan 9-Properti (Reference-Bounded TOPSIS)", color=INK, fontsize=10.5, pad=10)
    ax.tick_params(colors=INK, labelsize=9)
    plt.tight_layout()
    return fig


def plot_image_histograms(plain_arr: np.ndarray, cipher_arr: np.ndarray, mode: str) -> plt.Figure:
    is_rgb = plain_arr.ndim == 3 and plain_arr.shape[2] >= 3
    if not is_rgb:
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.3), facecolor=BG_PAPER)
        for ax, arr, title, col in [
            (axes[0], plain_arr, "Histogram Citra Asli (Plain)", BASELINE_SLATE),
            (axes[1], cipher_arr, f"Histogram Citra Terenkripsi (AES-128 {mode})", ACCENT),
        ]:
            ax.set_facecolor("#FFFFFF")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            counts = np.bincount(arr.ravel(), minlength=256)
            ax.bar(range(256), counts, width=1.0, color=col, alpha=0.88)
            ax.set_title(title, color=INK, fontsize=10)
            ax.set_xlabel("Intensitas Piksel (0-255)", color=INK, fontsize=9)
            ax.set_ylabel("Frekuensi", color=INK, fontsize=9)
            ax.set_xlim(0, 255)
            ax.tick_params(colors=INK, labelsize=8.5)
        plt.tight_layout()
        return fig

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.5), facecolor=BG_PAPER)
    channels = [("Merah (R)", 0, "#B91C1C"), ("Hijau (G)", 1, "#15803D"), ("Biru (B)", 2, "#1D4ED8")]
    for ax, arr, title in [
        (axes[0], plain_arr, "Histogram RGB Citra Asli (Plain)"),
        (axes[1], cipher_arr, f"Histogram RGB Citra Terenkripsi (AES-128 {mode})"),
    ]:
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.22, color="#94A3B8")
        for cname, ch, col in channels:
            counts = np.bincount(arr[:, :, ch].ravel(), minlength=256)
            ax.plot(range(256), counts, color=col, lw=1.3, alpha=0.85, label=cname)
        ax.set_title(title, color=INK, fontsize=10)
        ax.set_xlabel("Intensitas Piksel (0-255)", color=INK, fontsize=9)
        ax.set_ylabel("Frekuensi", color=INK, fontsize=9)
        ax.set_xlim(0, 255)
        ax.legend(fontsize=8.5, frameon=True)
        ax.tick_params(colors=INK, labelsize=8.5)
    plt.tight_layout()
    return fig


def build_benchmark_table(data: dict) -> pd.DataFrame:
    raw_m = data["sbox_metrics"]["Raw-Logistic"]
    dc_m = data["sbox_metrics"]["DCGWO-Logistic"]
    aes_m = data["sbox_metrics"]["AES-128 S-Box"]
    dc_5 = data["summary_5seed_mean_std"]["DCGWO-Logistic"]
    ref_t = data["ref_bounded_topsis_9"]

    rows = [
        ("1. Nonlinearity (NL, mean 8 bit)", "Lebih tinggi", f"{raw_m['NL']:.2f}", f"{dc_m['NL']:.2f}", f"{dc_5['NL']['mean']:.2f} +/- {dc_5['NL']['std']:.2f}", f"{aes_m['NL']:.2f}", "Mendekati"),
        ("1b. CompNL_min (255 mask)", "Lebih tinggi", f"{raw_m['CompNL_min']}", f"{dc_m['CompNL_min']}", f"{dc_5['CompNL_min']['mean']:.2f} +/- {dc_5['CompNL_min']['std']:.2f}", f"{aes_m['CompNL_min']}", "Mendekati"),
        ("2. Strict Avalanche Criterion (SAC)", "Mendekati 0.5", f"{raw_m['SAC']:.5f}", f"{dc_m['SAC']:.5f}", f"{dc_5['SAC']['mean']:.5f} +/- {dc_5['SAC']['std']:.5f}", f"{aes_m['SAC']:.5f}", "Setara"),
        ("2b. SAC_RMSE (64 sel)", "Lebih rendah", f"{raw_m['SAC_RMSE']:.5f}", f"{dc_m['SAC_RMSE']:.5f}", f"{dc_5['SAC_RMSE']['mean']:.5f} +/- {dc_5['SAC_RMSE']['std']:.5f}", f"{aes_m['SAC_RMSE']:.5f}", "Lebih baik (floor 0.03125)"),
        ("3. BIC-NL (28 pasangan)", "Lebih tinggi", f"{raw_m['BIC_NL']:.2f}", f"{dc_m['BIC_NL']:.2f}", f"{dc_5['BIC_NL']['mean']:.2f} +/- {dc_5['BIC_NL']['std']:.2f}", f"{aes_m['BIC_NL']:.2f}", "Mendekati"),
        ("4. BIC-SAC (mean 28 pasangan)", "Mendekati 0.5", f"{raw_m['BIC_SAC']:.5f}", f"{dc_m['BIC_SAC']:.5f}", f"{dc_5['BIC_SAC']['mean']:.5f} +/- {dc_5['BIC_SAC']['std']:.5f}", f"{aes_m['BIC_SAC']:.5f}", "Setara"),
        ("4b. BIC-SAC_RMSE", "Lebih rendah", f"{raw_m['BIC_SAC_RMSE']:.5f}", f"{dc_m['BIC_SAC_RMSE']:.5f}", f"{dc_5['BIC_SAC_RMSE']['mean']:.5f} +/- {dc_5['BIC_SAC_RMSE']['std']:.5f}", f"{aes_m['BIC_SAC_RMSE']:.5f}", "Mendekati"),
        ("5. Linear Approx. Prob. (LAP)", "Lebih rendah", f"{raw_m['LAP']:.5f}", f"{dc_m['LAP']:.5f}", f"{dc_5['LAP']['mean']:.5f} +/- {dc_5['LAP']['std']:.5f}", f"{aes_m['LAP']:.5f}", "Mendekati"),
        ("6. Differential Approx. Prob. (DAP)", "Lebih rendah", f"{raw_m['DAP']:.5f}", f"{dc_m['DAP']:.5f}", f"{dc_5['DAP']['mean']:.5f} +/- {dc_5['DAP']['std']:.5f}", f"{aes_m['DAP']:.5f}", "Mendekati"),
        ("7. Strength Value (SV)", "Lebih rendah", f"{raw_m['SV']:.5f}", f"{dc_m['SV']:.5f}", f"{dc_5['SV']['mean']:.2f} +/- {dc_5['SV']['std']:.2f}", f"{aes_m['SV']:.5f}", "Mendekati"),
        ("8. Differential Uniformity (DU)", "Lebih rendah", f"{raw_m['DU']}", f"{dc_m['DU']}", f"{dc_5['DU']['mean']:.2f} +/- {dc_5['DU']['std']:.2f}", f"{aes_m['DU']}", "Mendekati"),
        ("9. Algebraic Degree (AD, 8 bit)", "Lebih tinggi (maks 7)", f"{raw_m['AD']}", f"{dc_m['AD']}", f"{dc_5['AD']['mean']:.2f} +/- {dc_5['AD']['std']:.2f}", f"{aes_m['AD']}", "Sama (7)"),
        ("9b. CompAD_min (255 mask)", "Lebih tinggi (maks 7)", f"{raw_m['CompAD_min']}", f"{dc_m['CompAD_min']}", f"{dc_5['CompAD_min']['mean']:.2f} +/- {dc_5['CompAD_min']['std']:.2f}", f"{aes_m['CompAD_min']}", "Sama (7)"),
        ("10. Fixed / Opp. Fixed Points (FP/OFP)", "Lebih rendah (ideal 0)", f"{raw_m['FP']} / {raw_m['OFP']}", f"{dc_m['FP']} / {dc_m['OFP']}", f"{dc_5['FP']['mean']:.2f} / {dc_5['OFP']['mean']:.2f}", f"{aes_m['FP']} / {aes_m['OFP']}", "Sama (0 / 0)"),
        ("11. Transparency Order (TO)", "Lebih rendah", f"{raw_m['TO']:.5f}", f"{dc_m['TO']:.5f}", f"{dc_5['TO']['mean']:.5f} +/- {dc_5['TO']['std']:.5f}", f"{aes_m['TO']:.5f}", "Lebih baik"),
        ("Skor Ref-TOPSIS (9 Properti)", "Mendekati 1.0", f"{ref_t['Raw-Logistic']['topsis_score']:.5f}", f"{ref_t['DCGWO-Logistic']['topsis_score']:.5f}", f"{dc_5['TOPSIS']['mean']:.4f} +/- {dc_5['TOPSIS']['std']:.4f}", f"{ref_t['AES-128 S-Box']['topsis_score']:.5f}", "Benchmark #2"),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "Metrik Kriptografi",
            "Target",
            "Raw-Logistic (Baseline)",
            "DCGWO-Logistic (Terpilih)",
            "DCGWO-Logistic (5-Seed Mean +/- Std)",
            "AES-128 S-Box (Benchmark)",
            "Evaluasi vs AES-128",
        ],
    )


def _randomize_key_iv() -> None:
    st.session_state["aes_key_hex"] = secrets.token_hex(16)
    st.session_state["aes_iv_hex"] = secrets.token_hex(16)


def _reset_key_iv() -> None:
    st.session_state["aes_key_hex"] = DEFAULT_KEY_HEX
    st.session_state["aes_iv_hex"] = DEFAULT_IV_HEX


def main() -> None:
    st.title("Rekayasa S-Box Non-Aljabar dengan DCGWO-Logistic & AES-128")
    st.markdown(
        '<p class="app-subtitle">Dashboard hasil eksperimen konstruksi S-Box 8-bit non-aljabar '
        '(Discrete Logistic-Chaotic Grey Wolf Optimizer v2), validasi 11 metrik kriptografi terhadap '
        'standar AES-128, serta enkripsi dan dekripsi citra AES-128.</p>',
        unsafe_allow_html=True,
    )

    try:
        data = get_experiment_data()
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        st.error(f"Gagal memuat data eksperimen: {exc}")
        st.info("Pastikan file results/dcgwo_results.json tersedia di repositori sebelum menjalankan aplikasi.")
        st.stop()

    winner_seed = data["winner_seed"]
    dc_m = data["sbox_metrics"]["DCGWO-Logistic"]
    aes_m = data["sbox_metrics"]["AES-128 S-Box"]
    raw_t = data["ref_bounded_topsis_9"]["Raw-Logistic"]["topsis_score"]
    dc_t = data["ref_bounded_topsis_9"]["DCGWO-Logistic"]["topsis_score"]
    aes_t = data["ref_bounded_topsis_9"]["AES-128 S-Box"]["topsis_score"]

    st.markdown(
        f"""
        <div class="summary-strip">
            <strong>Ringkasan Eksperimen (Seed Terbaik: {winner_seed})</strong><br>
            <span>
                Metode non-aljabar <code>DCGWO-Logistic</code> (tanpa GF(2^8) atau transformasi afine)
                meningkatkan skor gabungan Ref-TOPSIS dari <strong>{raw_t:.4f}</strong> (Raw-Logistic) menjadi
                <strong>{dc_t:.4f}</strong> (vs. benchmark AES-128: <strong>{aes_t:.4f}</strong>),
                dengan Nonlinearity rata-rata <strong>{dc_m['NL']:.2f}</strong>,
                SAC_RMSE <strong>{dc_m['SAC_RMSE']:.5f}</strong> (AES-128: {aes_m['SAC_RMSE']:.5f}),
                CompAD_min <strong>{dc_m['CompAD_min']}</strong>, dan <strong>{dc_m['FP']} FP / {dc_m['OFP']} OFP</strong>.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_construct, tab_benchmark, tab_image = st.tabs(
        [
            "1. Konstruksi & Tabel S-Box",
            "2. Validitas & 11 Metrik Kriptografi",
            "3. Enkripsi & Dekripsi Citra AES-128",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: S-Box Construction, Inspector & Live Demo
    # ------------------------------------------------------------------
    with tab_construct:
        st.subheader("Inspeksi S-Box 16 x 16 & Inverse S-Box")
        st.markdown(
            '<p class="section-note">Pilih varian S-Box hasil eksperimen notebook (atau hasil Demo Live jika sudah dijalankan), '
            'lalu inspeksi pemetaan byte ke byte dan unduh dalam format CSV atau JSON.</p>',
            unsafe_allow_html=True,
        )

        available_sboxes = {
            "DCGWO-Logistic (Final, Seed 0.414213562)": data["sboxes"]["DCGWO-Logistic"],
            "AES-128 S-Box (Benchmark Standar)": data["sboxes"]["AES-128 S-Box"],
            "Raw-Logistic (Baseline 1-Draw)": data["sboxes"]["Raw-Logistic"],
        }
        if "live_demo_result" in st.session_state:
            live_res = st.session_state["live_demo_result"]
            available_sboxes[f"Hasil Demo Live (Seed {live_res['seed']})"] = live_res["sbox"].tolist()

        col_sel, col_fmt, col_dir = st.columns([2, 1, 1])
        with col_sel:
            selected_name = st.selectbox("Pilih S-Box", list(available_sboxes.keys()), key="inspect_sbox_name")
        with col_fmt:
            fmt_choice = st.radio("Format Tampilan", ["Hexadecimal", "Decimal"], horizontal=True, key="inspect_fmt")
        with col_dir:
            table_dir = st.radio("Arah Tabel", ["Forward (S)", "Inverse (S^-1)"], horizontal=True, key="inspect_dir")

        active_sbox = np.asarray(available_sboxes[selected_name], dtype=np.int32)
        active_inv = compute_inverse_sbox(active_sbox)
        shown_table = active_sbox if table_dir == "Forward (S)" else active_inv

        df_table = format_sbox_dataframe(shown_table, fmt_choice)
        st.dataframe(df_table, width="stretch")

        # Interactive byte lookup + real downloads
        col_lookup, col_dl1, col_dl2 = st.columns([2, 1, 1])
        with col_lookup:
            byte_in = st.number_input("Uji Pemetaan Byte Input (0 - 255)", min_value=0, max_value=255, value=0, step=1)
            y_out = int(active_sbox[int(byte_in)])
            x_back = int(active_inv[y_out])
            st.caption(
                f"S(0x{int(byte_in):02X} / {int(byte_in)}) = 0x{y_out:02X} ({y_out})  |  "
                f"S^-1(0x{y_out:02X}) = 0x{x_back:02X} ({x_back})"
            )
        with col_dl1:
            st.download_button(
                label="Unduh S-Box (CSV)",
                data=sbox_to_csv_bytes(shown_table),
                file_name=f"{selected_name.split(' ')[0].lower()}_{'inv_' if table_dir.startswith('Inverse') else ''}sbox.csv",
                mime="text/csv",
                width="stretch",
            )
        with col_dl2:
            json_payload = json.dumps(
                {
                    "name": selected_name,
                    "sbox": active_sbox.tolist(),
                    "inv_sbox": active_inv.tolist(),
                },
                indent=2,
            ).encode("utf-8")
            st.download_button(
                label="Unduh S-Box (JSON)",
                data=json_payload,
                file_name=f"{selected_name.split(' ')[0].lower()}_sbox.json",
                mime="application/json",
                width="stretch",
            )

        st.divider()
        st.subheader("Demo Konstruksi Live (DCGWO-Logistic)")
        st.markdown(
            '<p class="section-note">Jalankan simulasi konstruksi S-Box non-aljabar secara langsung di browser '
            'menggunakan 1D Logistic Chaotic Map (mu = 3.9999) + Phase Whitening + WCF. '
            'Demo ini memakai NumPy murni dengan budget iterasi ringkas agar responsif saat dihosting gratis.</p>',
            unsafe_allow_html=True,
        )

        with st.form("live_dcgwo_form"):
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                seed_input = st.number_input(
                    "Chaotic Seed x0 (0 < x0 < 1)",
                    min_value=0.0001,
                    max_value=0.9999,
                    value=0.414213562,
                    format="%.6f",
                )
            with c2:
                gens_input = st.slider("Generasi", min_value=3, max_value=12, value=6)
            with c3:
                alpha_input = st.slider("Langkah Leader / Gen", min_value=100, max_value=1000, value=350, step=50)
            with c4:
                pack_input = st.slider("Ukuran Kawanan (Wolf)", min_value=4, max_value=10, value=6)

            submitted_demo = st.form_submit_button("Jalankan Demo Konstruksi S-Box", type="primary")

        if submitted_demo:
            if abs(seed_input - 0.25) < 1e-6 or abs(seed_input - 0.5) < 1e-6 or abs(seed_input - 0.75) < 1e-6:
                st.error("Seed x0 tidak boleh tepat di titik singularitas 0.25, 0.50, atau 0.75 pada Logistic Map.")
            else:
                prog_bar = st.progress(0, text="Memulai inisialisasi Logistic Map...")
                status_text = st.empty()

                def _on_progress(step: int, total: int, msg: str) -> None:
                    prog_bar.progress(min(1.0, step / max(total, 1)), text=msg)
                    status_text.caption(msg)

                with st.spinner("Mengoptimasi permutasi S-Box dengan DCGWO-Logistic..."):
                    live_out = run_live_dcgwo_demo(
                        seed=float(seed_input),
                        pack_size=int(pack_input),
                        generations=int(gens_input),
                        alpha_steps=int(alpha_input),
                        omega_burst=max(40, int(alpha_input) // 5),
                        progress_callback=_on_progress,
                    )
                st.session_state["live_demo_result"] = live_out
                prog_bar.empty()
                status_text.empty()

        if "live_demo_result" in st.session_state:
            lr = st.session_state["live_demo_result"]
            lm = lr["metrics"]
            rm = lr["raw_metrics"]
            st.success(
                f"Konstruksi selesai dalam {lr['elapsed_sec']:.2f} detik | "
                f"Validitas: {'PASS (Bijective & Balanced)' if lr['validity']['valid'] else 'FAIL'}"
            )
            mcol1, mcol2, mcol3, mcol4 = st.columns(4)
            mcol1.metric("NL (Mean 8 Bit)", f"{lm['NL']:.2f}", f"{lm['NL'] - rm['NL']:+.2f} vs Raw")
            mcol2.metric("CompNL_min", f"{lm['CompNL_min']}", f"{lm['CompNL_min'] - rm['CompNL_min']:+d} vs Raw")
            mcol3.metric("FP / OFP", f"{lm['FP']} / {lm['OFP']}")
            mcol4.metric("Ref-TOPSIS", f"{lr['topsis']['topsis_score']:.4f}", f"{lr['topsis']['topsis_score'] - lr['raw_topsis']['topsis_score']:+.4f} vs Raw")

            fig_conv = plot_live_convergence(lr["history"])
            st.pyplot(fig_conv, width="stretch")
            plt.close(fig_conv)

        with st.expander("Lihat Grafik Eksperimen Penuh dari Notebook (5-Seed & Phase Whitening)"):
            conv_img = RESULTS_DIR / "dcgwo_convergence.png"
            white_img = RESULTS_DIR / "chaotic_logistic_whitening.png"
            if conv_img.exists():
                st.image(str(conv_img), caption="Konvergensi 5-Seed DCGWO-Logistic pada Notebook (900.000+ evaluasi per seed)")
            if white_img.exists():
                st.image(str(white_img), caption="Perbandingan 1D Logistic Map Asli vs Phase-Whitened 2D Swap Coverage")
            if not conv_img.exists() and not white_img.exists():
                st.info("File gambar hasil notebook belum tersedia di folder results/.")

    # ------------------------------------------------------------------
    # TAB 2: Validity & 11-Metric Benchmark
    # ------------------------------------------------------------------
    with tab_benchmark:
        st.subheader("1. Verifikasi Validitas Wajib S-Box")
        st.markdown(
            '<p class="section-note">Sebelum menguji kekuatan kriptografi, setiap kandidat S-Box harus memenuhi dua syarat wajib: '
            '<strong>Bijective</strong> (256 nilai unik 0 sampai 255) dan <strong>Balanced</strong> (tepat 128 nol dan 128 satu pada setiap bit f0..f7).</p>',
            unsafe_allow_html=True,
        )

        val_source_choice = st.selectbox(
            "Pilih S-Box untuk Pemeriksaan Validitas",
            ["DCGWO-Logistic", "AES-128 S-Box", "Raw-Logistic"],
            key="validity_select",
        )
        val_info = data["validity"][val_source_choice]
        vcol1, vcol2, vcol3 = st.columns(3)
        vcol1.metric("Nilai Unik (Bijective)", f"{val_info['unique_count']} / 256", "PASS" if val_info["bijective"] else "FAIL")
        vcol2.metric("Keseimbangan Bit (Balanced)", "8 / 8 Bit Seimbang" if val_info["balanced"] else "Tidak Seimbang", "PASS" if val_info["balanced"] else "FAIL")
        vcol3.metric("Status Validitas Keseluruhan", "VALID" if val_info["valid"] else "TIDAK VALID")

        bit_df = pd.DataFrame(val_info["bit_counts"])
        bit_df["bit"] = bit_df["bit"].apply(lambda b: f"f_{b}")
        bit_df["balanced"] = bit_df["balanced"].apply(lambda ok: "PASS (128 / 128)" if ok else "FAIL")
        bit_df.columns = ["Fungsi Koordinat", "Jumlah Bit 0", "Jumlah Bit 1", "Status Keseimbangan"]
        st.dataframe(bit_df, width="stretch", hide_index=True)

        st.subheader("2. Benchmark 11 Metrik Kriptografi vs Standard AES-128")
        bench_df = build_benchmark_table(data)
        st.dataframe(bench_df, width="stretch", hide_index=True)

        with st.expander("Detail Hasil Per-Seed (5 Seed Irasional Independen)"):
            seed_df = pd.DataFrame(data["per_seed_runs"])
            seed_df = seed_df[
                ["seed", "NL", "CompNL_min", "BIC_NL", "SAC_RMSE", "BIC_SAC_RMSE", "DU", "CompAD_min", "FP", "OFP", "TO", "topsis_score", "elapsed_sec"]
            ]
            seed_df.columns = [
                "Seed x0", "NL", "CompNL_min", "BIC-NL", "SAC_RMSE", "BIC-SAC_RMSE", "DU", "CompAD_min", "FP", "OFP", "TO", "Ref-TOPSIS", "Durasi (dtk)"
            ]
            st.dataframe(seed_df, width="stretch", hide_index=True)

        st.subheader("3. Visualisasi Matriks 8 x 8 SAC dan Skor Ref-TOPSIS")
        fig_sac = plot_sac_heatmaps(
            dc_m["SAC_matrix"],
            aes_m["SAC_matrix"],
            dc_m["SAC_RMSE"],
            aes_m["SAC_RMSE"],
        )
        st.pyplot(fig_sac, width="stretch")
        plt.close(fig_sac)

        fig_topsis = plot_topsis_comparison(data)
        st.pyplot(fig_topsis, width="stretch")
        plt.close(fig_topsis)

    # ------------------------------------------------------------------
    # TAB 3: AES-128 Image Encryption & Decryption
    # ------------------------------------------------------------------
    with tab_image:
        st.subheader("Uji Enkripsi & Dekripsi Citra AES-128")
        st.markdown(
            '<p class="section-note">Uji implementasi S-Box pilihan pada algoritma AES-128 (SubBytes, KeyExpansion, dan InvSubBytes) '
            'menggunakan citra standar eksperimen atau citra unggahan Anda sendiri, lengkap dengan metrik Entropy, Histogram, NPCR, UACI, dan verifikasi lossless (MSE = 0).</p>',
            unsafe_allow_html=True,
        )

        # Initialize key/iv session state once
        if "aes_key_hex" not in st.session_state:
            st.session_state["aes_key_hex"] = DEFAULT_KEY_HEX
        if "aes_iv_hex" not in st.session_state:
            st.session_state["aes_iv_hex"] = DEFAULT_IV_HEX

        sample_list = list_sample_images()
        src_col1, src_col2 = st.columns([1.2, 1.8])
        with src_col1:
            img_source = st.radio("Sumber Citra", ["Citra Sampel Proyek", "Unggah Citra Sendiri"], key="img_source")
            uploaded_file = None
            selected_sample = None
            if img_source == "Citra Sampel Proyek":
                if not sample_list:
                    st.warning("Folder samples/ tidak ditemukan atau kosong. Silakan unggah citra sendiri.")
                else:
                    selected_sample = st.selectbox("Pilih Citra Sampel", sample_list, key="sample_img_name")
            else:
                uploaded_file = st.file_uploader(
                    "Unggah Citra (PNG, JPG, TIFF, BMP)",
                    type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
                    key="uploaded_img",
                )

        with src_col2:
            sbox_choices = {
                "DCGWO-Logistic (Final)": data["sboxes"]["DCGWO-Logistic"],
                "AES-128 S-Box (Standar)": data["sboxes"]["AES-128 S-Box"],
                "Raw-Logistic (Baseline)": data["sboxes"]["Raw-Logistic"],
            }
            if "live_demo_result" in st.session_state:
                sbox_choices["Hasil Demo Live"] = st.session_state["live_demo_result"]["sbox"].tolist()

            c_sb, c_mode = st.columns(2)
            with c_sb:
                cipher_sbox_name = st.selectbox("S-Box yang Digunakan", list(sbox_choices.keys()), key="cipher_sbox")
            with c_mode:
                cipher_mode = st.selectbox("Mode Operasi AES-128", ["CBC", "ECB"], key="cipher_mode")

            if cipher_mode == "ECB":
                st.caption("Catatan: Mode ECB mengenkripsi setiap blok 16-byte secara independen sehingga pola visual area datar masih dapat terlihat dan 1-bit flip hanya mengubah 1 blok.")

            k_col, iv_col = st.columns(2)
            with k_col:
                key_hex_in = st.text_input("Key 128-bit (32 karakter hex)", key="aes_key_hex")
            with iv_col:
                iv_hex_in = st.text_input(
                    "IV 128-bit (32 karakter hex)",
                    key="aes_iv_hex",
                    disabled=(cipher_mode == "ECB"),
                    help="Digunakan pada mode CBC.",
                )

            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                st.button("Acak Key & IV 128-bit", width="stretch", on_click=_randomize_key_iv)
            with btn_col2:
                st.button("Reset ke Vektor Uji Proyek", width="stretch", on_click=_reset_key_iv)

        # Load selected image safely (explicit empty & error states)
        plain_img_arr: np.ndarray | None = None
        img_label = ""
        if img_source == "Citra Sampel Proyek" and selected_sample:
            try:
                plain_img_arr = np.array(Image.open(SAMPLES_DIR / selected_sample))
                img_label = selected_sample
            except Exception as exc:
                st.error(f"Gagal membaca gambar sampel '{selected_sample}': {exc}")
        elif img_source == "Unggah Citra Sendiri":
            if uploaded_file is None:
                st.info("Belum ada citra yang diunggah. Pilih file PNG, JPG, TIFF, atau BMP di atas untuk memulai enkripsi.")
            else:
                try:
                    pil_img = Image.open(uploaded_file)
                    if pil_img.mode not in ("L", "RGB"):
                        pil_img = pil_img.convert("RGB")
                    # Limit oversized uploads slightly to keep free-tier cloud CPU snappy, while informing the user
                    if max(pil_img.size) > 768:
                        pil_img.thumbnail((768, 768))
                        st.info(f"Resolusi gambar disesuaikan ke {pil_img.size[0]} x {pil_img.size[1]} piksel agar proses enkripsi tetap cepat.")
                    plain_img_arr = np.array(pil_img)
                    img_label = uploaded_file.name
                except Exception as exc:
                    st.error(f"File gambar tidak dapat diproses: {exc}")

        run_cipher_btn = st.button("Jalankan Enkripsi, Uji NPCR/UACI & Dekripsi", type="primary")
        if run_cipher_btn:
            if plain_img_arr is None:
                st.error("Pilih citra sampel atau unggah citra terlebih dahulu sebelum menjalankan enkripsi.")
            else:
                try:
                    key_bytes = parse_hex_128bit(key_hex_in, label="Key 128-bit")
                    iv_bytes = parse_hex_128bit(iv_hex_in, label="IV 128-bit") if cipher_mode == "CBC" else bytes(16)
                    with st.spinner(f"Menjalankan AES-128 ({cipher_mode}) dan menghitung Entropy, NPCR, UACI..."):
                        prop_res = eval_image_cipher(
                            sbox_choices[cipher_sbox_name],
                            plain_img_arr,
                            key_bytes,
                            iv_bytes,
                            mode=cipher_mode,
                        )
                        aes_ref_res = eval_image_cipher(
                            AES_SBOX,
                            plain_img_arr,
                            key_bytes,
                            iv_bytes,
                            mode=cipher_mode,
                        )
                    st.session_state["last_img_eval"] = {
                        "label": img_label,
                        "sbox_name": cipher_sbox_name,
                        "plain_img": plain_img_arr,
                        "prop": prop_res,
                        "aes_ref": aes_ref_res,
                    }
                except ValueError as exc:
                    st.error(f"Input tidak valid: {exc}")
                except Exception as exc:
                    st.error(f"Terjadi kesalahan saat memproses citra: {exc}")

        if "last_img_eval" in st.session_state:
            ev = st.session_state["last_img_eval"]
            pr = ev["prop"]
            ar = ev["aes_ref"]

            loss_status = "PASS (Identik 100%, MSE = 0.0)" if pr["lossless"] else f"FAIL (MSE = {pr['mse']:.6f})"
            st.success(
                f"Hasil {ev['label']} dengan {ev['sbox_name']} (AES-128 {pr['mode']}): "
                f"Dekripsi Lossless: {loss_status} | Waktu Enkripsi: {pr['enc_sec']:.3f} dtk | Dekripsi: {pr['dec_sec']:.3f} dtk"
            )

            img_c1, img_c2, img_c3 = st.columns(3)
            with img_c1:
                st.image(ev["plain_img"], caption=f"Citra Asli ({ev['plain_img'].shape})", width="stretch")
            with img_c2:
                st.image(pr["cipher_img"], caption=f"Cipher Image (AES-128 {pr['mode']})", width="stretch")
                st.download_button(
                    "Unduh Cipher Image (PNG)",
                    data=image_to_png_bytes(pr["cipher_img"]),
                    file_name=f"cipher_{pr['mode'].lower()}.png",
                    mime="image/png",
                    width="stretch",
                )
            with img_c3:
                st.image(pr["dec_img"], caption=f"Decrypted Image (MSE = {pr['mse']:.1f})", width="stretch")
                st.download_button(
                    "Unduh Decrypted Image (PNG)",
                    data=image_to_png_bytes(pr["dec_img"]),
                    file_name="decrypted.png",
                    mime="image/png",
                    width="stretch",
                )

            st.markdown("#### Metrik Keamanan Citra vs Standard AES-128")
            img_metrics_df = pd.DataFrame(
                [
                    ("Shannon Entropy (Plain)", f"{pr['plain_entropy']:.5f}", f"{ar['plain_entropy']:.5f}", "Referensi citra asli"),
                    ("Shannon Entropy (Cipher)", f"{pr['cipher_entropy']:.5f}", f"{ar['cipher_entropy']:.5f}", "Ideal mendekati 8.0"),
                    ("NPCR (1-Bit Flip Piksel Awal PT0)", f"{pr['npcr_pt_first']:.4f}%", f"{ar['npcr_pt_first']:.4f}%", "Ideal ~99.6094% (CBC)"),
                    ("UACI (1-Bit Flip Piksel Awal PT0)", f"{pr['uaci_pt_first']:.4f}%", f"{ar['uaci_pt_first']:.4f}%", "Ideal ~33.4635% (CBC)"),
                    ("NPCR (1-Bit Flip Piksel Tengah)", f"{pr['npcr_pt_center']:.4f}%", f"{ar['npcr_pt_center']:.4f}%", "Transparansi propagasi CBC (~49.8%)"),
                    ("NPCR (1-Bit Flip Key)", f"{pr['npcr_key']:.4f}%", f"{ar['npcr_key']:.4f}%", "Ideal ~99.6094%"),
                    ("UACI (1-Bit Flip Key)", f"{pr['uaci_key']:.4f}%", f"{ar['uaci_key']:.4f}%", "Ideal ~33.4635%"),
                    ("Lossless Decryption (MSE)", f"{pr['mse']:.1f} ({'PASS' if pr['lossless'] else 'FAIL'})", f"{ar['mse']:.1f} ({'PASS' if ar['lossless'] else 'FAIL'})", "Wajib MSE = 0.0"),
                ],
                columns=["Metrik Citra", ev["sbox_name"], "Standard AES-128", "Target / Keterangan"],
            )
            st.dataframe(img_metrics_df, width="stretch", hide_index=True)

            fig_hist = plot_image_histograms(ev["plain_img"], pr["cipher_img"], pr["mode"])
            st.pyplot(fig_hist, width="stretch")
            plt.close(fig_hist)

        with st.expander("Hasil Benchmark Citra Tersimpan dari Notebook (Mandrill Grayscale & RGB, Mode CBC)"):
            saved_rows = []
            for img_name, bundle in data["image_evaluation"].items():
                for s_label, vals in bundle.items():
                    saved_rows.append(
                        (
                            img_name,
                            s_label,
                            f"{vals['plain_entropy']:.5f}",
                            f"{vals['cipher_entropy']:.5f}",
                            f"{vals['npcr_pt_first']:.4f}%",
                            f"{vals['uaci_pt_first']:.4f}%",
                            f"{vals['npcr_pt_center']:.4f}%",
                            f"{vals['npcr_key']:.4f}%",
                            f"{vals['uaci_key']:.4f}%",
                            "PASS (0.0)" if vals["lossless"] else "FAIL",
                        )
                    )
            saved_df = pd.DataFrame(
                saved_rows,
                columns=[
                    "Citra Uji", "S-Box", "H(Plain)", "H(Cipher)", "NPCR (PT0)", "UACI (PT0)", "NPCR (Mid)", "NPCR (Key)", "UACI (Key)", "Lossless"
                ],
            )
            st.dataframe(saved_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
