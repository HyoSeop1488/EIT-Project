#!/usr/bin/env python3
"""
Generate publication-grade 300 DPI figures (Times New Roman / Liberation Serif)
and editable CSV source tables for Bab I & Bab II of QUICK-EIT KTI (MTIC 2027).

All numbers are strictly sourced from:
- kti_mtic2027/notes/MASTER_KNOWLEDGE_BASE.md
- eit_audit/stage3b_explore_fdeit/results/proposed_dielectric_params_verified.json
"""

import csv
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Paths (relative to this script)
SCRIPT_DIR = Path(__file__).resolve().parent
KTI_DIR = SCRIPT_DIR.parent
REPO_DIR = KTI_DIR.parent
FIG_DIR = KTI_DIR / "figures"
DATA_DIR = FIG_DIR / "data"
DIELECTRIC_JSON = (
    REPO_DIR
    / "eit_audit"
    / "stage3b_explore_fdeit"
    / "results"
    / "proposed_dielectric_params_verified.json"
)

FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Global academic typography: Times New Roman (Windows/macOS) -> Liberation Serif (Linux metric-identical)
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "figure.titlesize": 12.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)

# Academic muted color palette (colorblind-safe & print-friendly)
NAVY = "#1B365D"
BLUE = "#2B6CB0"
TEAL = "#2C7A7B"
AMBER = "#C05621"
CRIMSON = "#9B2C2C"
SLATE = "#718096"
LIGHT_GRAY = "#EDF2F7"
SOFT_BLUE = "#EBF4FF"
SOFT_TEAL = "#E6FFFA"
SOFT_RED = "#FFF5F5"


def style_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.5, alpha=0.5, color="#A0AEC0")
    ax.set_axisbelow(True)


def write_csv(filename, headers, rows):
    path = DATA_DIR / filename
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


# =============================================================================
# GAMBAR 1.1: Beban Katastropik JKN (2022-2025) & Eskalasi Biaya Kanker Payudara
# =============================================================================
def make_fig1_1():
    # Export CSV data for Excel editing
    write_csv(
        "fig1_1a_klaim_katastropik_jkn.csv",
        ["Tahun", "Total_Klaim_Triliun_Rp", "Catatan"],
        [
            [2022, 24.10, "BPJS Kesehatan (2025)"],
            [2024, 37.28, "BPJS Kesehatan (2025)"],
            [2025, 50.28, "59,94 juta kasus; 4 penyakit teratas = 96,0% (Rp48,25 T)"],
        ],
    )
    write_csv(
        "fig1_1b_biaya_stadium_payudara.csv",
        ["Stadium", "Biaya_Per_Pasien_USD", "Sumber"],
        [
            ["Stadium I", 29724, "Kemenkes RI (2024) RKN 2024-2034"],
            ["Stadium III", 57827, "Kemenkes RI (2024) RKN 2024-2034"],
            ["Stadium IV", 62108, "Kemenkes RI (2024) RKN 2024-2034"],
        ],
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    fig.subplots_adjust(wspace=0.32)

    # Panel (a): Klaim Katastropik BPJS 2022 -> 2024 -> 2025
    years = ["2022", "2024", "2025"]
    totals = [24.10, 37.28, 50.28]
    colors_a = [SLATE, BLUE, NAVY]

    bars1 = ax1.bar(years, totals, width=0.52, color=colors_a, edgecolor="#1A202C", linewidth=0.7)
    style_axes(ax1, "y")
    ax1.set_ylim(0, 66)
    ax1.set_ylabel("Total Klaim (Triliun Rupiah)")
    ax1.set_title("(a) Lonjakan Klaim 7 Penyakit Katastropik JKN", pad=10)

    for bar, val in zip(bars1, totals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.3,
            f"Rp{val:.2f} T".replace(".", ","),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#1A202C",
        )

    # Trend arrow 2022 -> 2025 (cleanly above bar labels)
    ax1.annotate(
        ">2× dalam 3 tahun\n(59,94 juta kasus)",
        xy=(1.92, 57.2),
        xytext=(0.45, 58.5),
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=SOFT_RED, edgecolor=CRIMSON, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.1, connectionstyle="arc3,rad=-0.10"),
    )

    # Compact breakdown callout for 2025
    ax1.text(
        0.03,
        0.71,
        "Porsi 2025 (96,0%):\n• Jantung: Rp17,35 T\n• Ginjal: Rp13,38 T\n• Kanker: Rp10,31 T\n• Stroke: Rp7,21 T",
        transform=ax1.transAxes,
        fontsize=8.2,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=LIGHT_GRAY, edgecolor="#CBD5E0", lw=0.7),
    )

    # Panel (b): Biaya Pengobatan Kanker Payudara per Stadium
    stages = ["Stadium I\n(Dini)", "Stadium III\n(Lanjut Lokal)", "Stadium IV\n(Metastasis)"]
    costs = [29724, 57827, 62108]
    colors_b = [TEAL, AMBER, CRIMSON]

    bars2 = ax2.bar(stages, costs, width=0.52, color=colors_b, edgecolor="#1A202C", linewidth=0.7)
    style_axes(ax2, "y")
    ax2.set_ylim(0, 84000)
    ax2.set_ylabel("Biaya Pengobatan per Pasien (USD)")
    ax2.set_title("(b) Eskalasi Biaya Kanker Payudara per Stadium", pad=10)
    ax2.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda x, _: f"{int(x):,}".replace(",", ".")))

    for bar, val in zip(bars2, costs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1700,
            f"USD {val:,}".replace(",", "."),
            ha="center",
            va="bottom",
            fontsize=9.3,
            fontweight="bold",
            color="#1A202C",
        )

    ax2.annotate(
        "Naik 2,09×\n(~70% pasien RI datang St. III–IV)",
        xy=(1.95, 71000),
        xytext=(0.48, 74500),
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=SOFT_RED, edgecolor=CRIMSON, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.1, connectionstyle="arc3,rad=-0.08"),
    )

    ax2.text(
        0.03,
        0.65,
        "Kesintasan 5 tahun:\n• Indonesia: 51,07%\n• AS / Australia:\n  84%–89,5%",
        transform=ax2.transAxes,
        fontsize=8.2,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=SOFT_BLUE, edgecolor=BLUE, lw=0.7),
    )

    fig.text(
        0.5,
        -0.04,
        "Sumber: BPJS Kesehatan (2025); Kementerian Kesehatan RI (2024); Sinaga et al. (2017).",
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#4A5568",
    )

    fig.savefig(FIG_DIR / "fig1_1_beban_jkn_kanker.png")
    plt.close(fig)


# =============================================================================
# GAMBAR 1.2: Kesenjangan Pencitraan (OECD) & Keterlambatan Diagnosis RS Rujukan
# =============================================================================
def make_fig1_2():
    write_csv(
        "fig1_2a_rasio_pencitraan.csv",
        ["Wilayah", "Unit_Per_1Juta_Penduduk", "Keterangan"],
        [
            ["Indonesia (MRI + CT)", 5.55, "MRI 1,11-2,0 + CT 4 unit/1 juta (titik tengah 5,55)"],
            ["Rata-rata OECD", 51.0, "Gabungan CT/MRI/PET per 1 juta (OECD, 2025)"],
            ["Jepang", 184.0, "Gabungan CT/MRI/PET per 1 juta (OECD, 2025)"],
        ],
    )
    write_csv(
        "fig1_2b_tunda_diagnosis_sardjito.csv",
        ["Kelompok_Stadium", "Median_Bulan_Gejala_ke_Diagnosis", "Sumber"],
        [
            ["Stadium I–II", 3, "Hutajulu et al. (2022), RSUP Dr. Sardjito (n=150)"],
            ["Semua Pasien (Median)", 7, "Hutajulu et al. (2022), RSUP Dr. Sardjito (n=150)"],
            ["Stadium III", 10, "Hutajulu et al. (2022), RSUP Dr. Sardjito (n=150)"],
            ["Stadium IV", 25, "Hutajulu et al. (2022), RSUP Dr. Sardjito (n=150)"],
        ],
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    fig.subplots_adjust(wspace=0.35)

    # Panel (a): Rasio Pencitraan per 1 Juta Penduduk
    regions = ["Indonesia\n(MRI 1,11–2,0 + CT 4)", "Rata-rata OECD\n(CT/MRI/PET)", "Jepang\n(CT/MRI/PET)"]
    vals_a = [5.55, 51.0, 184.0]
    colors_a = [CRIMSON, BLUE, NAVY]

    y_pos = np.arange(len(regions))
    bars1 = ax1.barh(y_pos, vals_a, height=0.52, color=colors_a, edgecolor="#1A202C", linewidth=0.7)
    style_axes(ax1, "x")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(regions)
    ax1.set_xlim(0, 220)
    ax1.set_xlabel("Jumlah Unit per 1 Juta Penduduk")
    ax1.set_title("(a) Kesenjangan Rasio Modalitas Pencitraan", pad=10)

    labels_a = ["~5,1–6,0\n(8–10× < OECD)", "51", "184"]
    for bar, lbl in zip(bars1, labels_a):
        ax1.text(
            bar.get_width() + 4,
            bar.get_y() + bar.get_height() / 2,
            lbl,
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color="#1A202C",
        )

    ax1.text(
        0.97,
        0.10,
        "Faskes Primer RI:\n• 0% MRI/CT di 10.268 Puskesmas\n• ~59% kab/kota belum punya\n  CT 64-slice siap layanan",
        transform=ax1.transAxes,
        fontsize=8.2,
        va="bottom",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=SOFT_RED, edgecolor=CRIMSON, lw=0.7),
    )

    # Panel (b): Median Waktu Gejala ke Diagnosis (RSUP Dr. Sardjito)
    groups = ["St. I–II", "Median\nTotal", "St. III", "St. IV"]
    months = [3, 7, 10, 25]
    colors_b = [TEAL, SLATE, AMBER, CRIMSON]

    bars2 = ax2.bar(groups, months, width=0.52, color=colors_b, edgecolor="#1A202C", linewidth=0.7)
    style_axes(ax2, "y")
    ax2.set_ylim(0, 31)
    ax2.set_ylabel("Median Waktu Gejala–Diagnosis (Bulan)")
    ax2.set_title("(b) Keterlambatan Diagnosis Kanker Payudara", pad=10)

    for bar, val in zip(bars2, months):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.7,
            f"{val} bln",
            ha="center",
            va="bottom",
            fontsize=9.3,
            fontweight="bold",
            color="#1A202C",
        )

    ax2.text(
        0.04,
        0.95,
        "Dampak Antrean Rujukan:\n• Tunda ≥1 bln → risiko St. III–IV\n  naik 3,03× (p = 0,012)\n• RSCM: 86% tunda terapi (med. 120 hr);\n  47% delay sistem dari antrean radiologi",
        transform=ax2.transAxes,
        fontsize=8.1,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=LIGHT_GRAY, edgecolor="#CBD5E0", lw=0.7),
    )

    fig.text(
        0.5,
        -0.04,
        "Sumber: OECD (2024, 2025); Kemenkes RI (2025); Gondhowiardjo et al. (2021); Hutajulu et al. (2022).",
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#4A5568",
    )

    fig.savefig(FIG_DIR / "fig1_2_kesenjangan_pencitraan.png")
    plt.close(fig)


# =============================================================================
# GAMBAR 2.1: Konduktivitas Jaringan (10 vs 100 kHz) & Impedansi Kontak z_l(w)
# =============================================================================
def make_fig2_1():
    with open(DIELECTRIC_JSON, "r", encoding="utf-8") as f:
        d = json.load(f)

    eval_tbl = d["evaluated_10_50_100kHz_table"]
    clotted_sigma = d["tissues"]["hemorrhage"]["clotted_blood_yang2016"]["sigma_f1"]

    tissues = [
        ("CSF (Cairan Otak)", eval_tbl["csf"]["10kHz"]["sigma"], eval_tbl["csf"]["100kHz"]["sigma"]),
        ("Darah Segar", eval_tbl["blood"]["10kHz"]["sigma"], eval_tbl["blood"]["100kHz"]["sigma"]),
        ("Otot (Proksi Scalp)", eval_tbl["muscle"]["10kHz"]["sigma"], eval_tbl["muscle"]["100kHz"]["sigma"]),
        ("Substansi Abu-abu", eval_tbl["brain_grey_matter"]["10kHz"]["sigma"], eval_tbl["brain_grey_matter"]["100kHz"]["sigma"]),
        ("Tulang Kanselus", eval_tbl["bone_cancellous"]["10kHz"]["sigma"], eval_tbl["bone_cancellous"]["100kHz"]["sigma"]),
        ("Darah Beku (50 kHz)*", clotted_sigma, clotted_sigma),
        ("Substansi Putih", eval_tbl["brain_white_matter"]["10kHz"]["sigma"], eval_tbl["brain_white_matter"]["100kHz"]["sigma"]),
        ("Lemak (Infiltrasi)", eval_tbl["fat_infiltrated"]["10kHz"]["sigma"], eval_tbl["fat_infiltrated"]["100kHz"]["sigma"]),
        ("Tulang Kortikal / Tengkorak", eval_tbl["bone_cortical"]["10kHz"]["sigma"], eval_tbl["bone_cortical"]["100kHz"]["sigma"]),
    ]

    write_csv(
        "fig2_1a_konduktivitas_jaringan.csv",
        ["Jaringan", "Sigma_10kHz_S_per_m", "Sigma_100kHz_S_per_m", "Sumber"],
        [[name, round(s10, 5), round(s100, 5), "Gabriel et al. (1996); *Yang et al. (2016, 2017a)"] for name, s10, s100 in tissues],
    )
    write_csv(
        "fig2_1b_impedansi_kontak_kepala.csv",
        ["Frekuensi_kHz", "Resistansi_R_Ohm", "Reaktansi_Abs_X_Ohm", "Magnitudo_Z_Ohm", "Sumber"],
        [
            [10, 420, 430, round(math.hypot(420, 430), 1), "Yang et al. (2017b), PLoS ONE"],
            [100, 96, 26, round(math.hypot(96, 26), 1), "Yang et al. (2017b), PLoS ONE"],
        ],
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.subplots_adjust(wspace=0.30)

    # Panel (a): Conductivity log-scale horizontal grouped bars
    names = [t[0] for t in tissues][::-1]
    s10 = [t[1] for t in tissues][::-1]
    s100 = [t[2] for t in tissues][::-1]
    y = np.arange(len(names))
    h = 0.36

    ax1.barh(y + h / 2, s10, height=h, color=BLUE, edgecolor="#1A202C", linewidth=0.5, label="10 kHz")
    ax1.barh(y - h / 2, s100, height=h, color=TEAL, edgecolor="#1A202C", linewidth=0.5, label="100 kHz")
    ax1.set_xscale("log")
    ax1.set_xlim(0.01, 5.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9.0)
    ax1.set_xlabel("Konduktivitas Listrik $\\sigma$ (S/m, skala logaritmik)")
    ax1.set_title("(a) Spektrum Konduktivitas Jaringan (10 vs 100 kHz)", pad=10)
    style_axes(ax1, "x")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E0")

    # Highlight skull shielding
    ax1.annotate(
        "Perisai resistif\ntengkorak (~0,02 S/m)",
        xy=(0.021, 0),
        xytext=(0.12, 0.35),
        fontsize=8.2,
        fontweight="bold",
        color=CRIMSON,
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0),
    )

    # Panel (b): Electrode-skin contact impedance z_l(w)
    x = np.arange(2)
    w = 0.25
    R_vals = [420, 96]
    X_vals = [430, 26]
    Z_vals = [math.hypot(420, 430), math.hypot(96, 26)]

    b1 = ax2.bar(x - w, R_vals, width=w, color=NAVY, edgecolor="#1A202C", lw=0.6, label="Resistansi $R$")
    b2 = ax2.bar(x, X_vals, width=w, color=AMBER, edgecolor="#1A202C", lw=0.6, label="Reaktansi $|X|$")
    b3 = ax2.bar(x + w, Z_vals, width=w, color=CRIMSON, edgecolor="#1A202C", lw=0.6, label="Magnitudo $|z_l|$")

    style_axes(ax2, "y")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["10 kHz\n(420 − 430j Ω)", "100 kHz\n(96 − 26j Ω)"])
    ax2.set_ylim(0, 720)
    ax2.set_ylabel("Impedansi Kontak Kulit–Elektroda (Ω)")
    ax2.set_title("(b) Dispersi Impedansi Kontak Kepala Manusia", pad=10)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E0", fontsize=8.3)

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 14,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#1A202C",
            )

    ax2.annotate(
        "Turun ~6×\n(wajib kalibrasi $c_i$)",
        xy=(1 + w, 125),
        xytext=(0.72, 360),
        ha="center",
        fontsize=8.4,
        fontweight="bold",
        color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=SOFT_RED, edgecolor=CRIMSON, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0),
    )

    fig.text(
        0.5,
        -0.04,
        "Sumber: Gabriel et al. (1996); *Yang et al. (2016, 2017a) untuk darah beku @ 50 kHz; Yang et al. (2017b) untuk impedansi kontak kepala.",
        ha="center",
        fontsize=8.3,
        style="italic",
        color="#4A5568",
    )

    fig.savefig(FIG_DIR / "fig2_1_dispersi_dielektrik_kontak.png")
    plt.close(fig)


# =============================================================================
# GAMBAR 2.2: Pergeseran Paradigma QUICK-EIT & Celah 5 Pilar SOTA (2021-2026)
# =============================================================================
def make_fig2_2():
    # Exact counts from Table 2.1 (17 experimental SOTA systems; Youssef Baby 2024 is scoping review)
    pillars = [
        "Portabel / Embedded",
        "Multi-Frekuensi / Kompleks",
        "Array Modular",
        "Mitigasi Electrode Shift",
        "TinyML / Task-Oriented",
        "Terpadu 5 Pilar Sekaligus",
    ]
    full_counts = [11, 4, 1, 4, 1, 0]
    partial_counts = [3, 2, 5, 1, 3, 0]

    write_csv(
        "fig2_2_cakupan_sota_2021_2026.csv",
        ["Pilar_Kapabilitas", "Studi_Penuh", "Studi_Parsial", "Total_Dari_17_Sistem_SOTA"],
        [[p, f, pr, f + pr] for p, f, pr in zip(pillars, full_counts, partial_counts)],
    )

    fig = plt.figure(figsize=(10.8, 5.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.25], hspace=0.38)

    # Panel (a): Paradigm shift schematic
    ax_top = fig.add_subplot(gs[0])
    ax_top.set_xlim(0, 10)
    ax_top.set_ylim(0, 3.2)
    ax_top.axis("off")
    ax_top.set_title("(a) Pergeseran Paradigma: EIT Konvensional vs QUICK-EIT (Stetoskop Bioelektrik)", pad=6)

    def draw_box(ax, x, y, w, h, text, fc, ec, tc="#1A202C", bold=False, fs=8.5):
        box = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.1,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fs,
            fontweight="bold" if bold else "normal",
            color=tc,
        )

    # Row 1: Conventional EIT
    ax_top.text(0.05, 2.45, "EIT\nKonvensional", ha="left", va="center", fontsize=9.0, fontweight="bold", color=SLATE)
    draw_box(ax_top, 1.35, 2.0, 1.85, 0.9, "Akuisisi 1 Frekuensi\n(tdEIT rentan jitter)", LIGHT_GRAY, SLATE)
    draw_box(ax_top, 3.60, 2.0, 2.25, 0.9, "Inversi Ill-Posed Berat\n(PC / GPU / Cloud)", LIGHT_GRAY, SLATE)
    draw_box(ax_top, 6.25, 2.0, 1.75, 0.9, "Citra Anatomi\nResolusi Rendah", LIGHT_GRAY, SLATE)
    draw_box(ax_top, 8.35, 2.0, 1.55, 0.9, "Interpretasi Ahli\n(Hanya RS/ICU)", SOFT_RED, CRIMSON, tc=CRIMSON)

    for x0, x1 in [(3.23, 3.57), (5.88, 6.22), (8.03, 8.32)]:
        ax_top.annotate("", xy=(x1, 2.45), xytext=(x0, 2.45), arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.2))

    # Row 2: QUICK-EIT
    ax_top.text(0.05, 0.85, "QUICK-EIT\n(Usulan)", ha="left", va="center", fontsize=9.0, fontweight="bold", color=NAVY)
    draw_box(ax_top, 1.35, 0.4, 1.85, 0.9, "fdEIT Simultan\n10 & 100 kHz Kompleks", SOFT_BLUE, BLUE)
    draw_box(ax_top, 3.60, 0.4, 2.25, 0.9, "Kalibrasi Kompleks $c_i$\n(Supresi Jitter 42–85×)", SOFT_BLUE, BLUE)
    draw_box(ax_top, 6.25, 0.4, 1.75, 0.9, "CircCNN_tiny + TinyGN\n(<6 KiB di MCU)", SOFT_TEAL, TEAL, bold=True)
    draw_box(ax_top, 8.35, 0.4, 1.55, 0.9, "Status Anomali +\nPeta 4Q / 8S Cepat", SOFT_TEAL, TEAL, tc=TEAL, bold=True)

    for x0, x1 in [(3.23, 3.57), (5.88, 6.22), (8.03, 8.32)]:
        ax_top.annotate("", xy=(x1, 0.85), xytext=(x0, 0.85), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.4))

    # Panel (b): SOTA 5-pillar gap chart
    ax_bot = fig.add_subplot(gs[1])
    y = np.arange(len(pillars))[::-1]
    b_full = ax_bot.barh(y, full_counts, height=0.55, color=NAVY, edgecolor="#1A202C", lw=0.6, label="Memenuhi Penuh (Ya)")
    b_part = ax_bot.barh(
        y,
        partial_counts,
        left=full_counts,
        height=0.55,
        color="#90CDF4",
        edgecolor="#1A202C",
        lw=0.6,
        label="Memenuhi Parsial",
    )
    style_axes(ax_bot, "x")
    ax_bot.set_yticks(y)
    ax_bot.set_yticklabels(pillars, fontsize=9.2)
    ax_bot.set_xlim(0, 17.5)
    ax_bot.set_xlabel("Jumlah Studi Sistem SOTA (dari n = 17 sistem eksperimental; + 1 scoping review)")
    ax_bot.set_title("(b) Cakupan 5 Pilar Kapabilitas pada Literatur SOTA EIT (2021–2026) & Celah Integrasi", pad=8)
    ax_bot.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E0")

    for yi, f, pr in zip(y, full_counts, partial_counts):
        tot = f + pr
        if tot == 0:
            ax_bot.text(
                0.35,
                yi,
                "0 / 17 studi → Celah Integrasi QUICK-EIT",
                va="center",
                ha="left",
                fontsize=9.2,
                fontweight="bold",
                color=CRIMSON,
            )
        else:
            ax_bot.text(
                tot + 0.3,
                yi,
                f"{f} penuh, {pr} parsial ({tot}/17)",
                va="center",
                ha="left",
                fontsize=8.8,
                color="#1A202C",
            )

    fig.text(
        0.5,
        -0.02,
        "Sumber: Sintesis SLR PRISMA 2020 (2021–2026) QUICK-EIT; perbandingan bersifat struktural/kapabilitas.",
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#4A5568",
    )

    fig.savefig(FIG_DIR / "fig2_2_paradigma_quickeit_dan_sota.png")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_1()
    make_fig1_2()
    make_fig2_1()
    make_fig2_2()
    print("Generated 4 figures + CSV data tables in:", FIG_DIR)
