# =====================================================================
# ANALISIS STATISTIK INFERENSIAL
# TOPIK 02: PENGARUH B-TREE INDEX TERHADAP LATENSI QUERY
# ANGGOTA 3 - INFERENTIAL STATISTICAL ANALYST
# =====================================================================
""" 
Analisis 30 pengukuran berpasangan untuk membandingkan latensi query:
1) Tanpa B-Tree Index
2) Dengan B-Tree Index

Definisi selisih:
    d = Tanpa_Index_ms - Dengan_BTree_Index_ms

Arah hipotesis utama:
    H0: mu_d <= 0
    H1: mu_d > 0

Paired t-test dipertahankan sebagai uji utama sementara sesuai petunjuk
khusus Topik 02. Shapiro-Wilk dan Wilcoxon dilaporkan secara transparan
sebagai pemeriksaan asumsi dan analisis pembanding/sensitivitas.

Script ini TIDAK mengubah workbook sumber. Hasil disimpan sebagai CSV
serta TXT di folder "Hasil Analisis" di samping file script.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import shapiro, skew, t, ttest_rel, wilcoxon


# ---------------------------------------------------------------------
# 1. KONFIGURASI PROYEK
# ---------------------------------------------------------------------

PROJECT_TITLE = "Pengaruh B-Tree Index terhadap Latensi Query"
SHEET_DATA = "Data_Mentah"
EXPECTED_N = 30
ALPHA = 0.05

FINAL_WORKBOOK_NAME = "UAS_Statistik_Kelompok3_Topik02_Final.xlsx"

REQUIRED_COLUMNS = [
    "Run",
    "Tanpa_Index_ms",
    "Dengan_BTree_Index_ms",
]

OUTPUT_FOLDER_NAME = "Hasil Analisis"
CSV_OUTPUT_NAME = "Data_Hasil_Analisis.csv"
TXT_OUTPUT_NAME = "Ringkasan_Hasil_Analisis.txt"


# ---------------------------------------------------------------------
# 2. MENEMUKAN WORKBOOK
# ---------------------------------------------------------------------

def resolve_excel_file(script_dir: Path, explicit_path: str | None = None) -> Path:
    """Temukan workbook final di folder script atau subfolder Data."""
    if explicit_path:
        requested = Path(explicit_path).expanduser()
        candidates = [
            requested if requested.is_absolute() else script_dir / requested,
            script_dir / "Data" / requested.name,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(
            f"Workbook tidak ditemukan: {explicit_path}\n"
            f"Letakkan workbook di folder: {script_dir}\n"
            "atau gunakan argumen --excel dengan path yang benar."
        )

    candidates = [
        script_dir / FINAL_WORKBOOK_NAME,
        script_dir / "Data" / FINAL_WORKBOOK_NAME,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        "Workbook final tidak ditemukan.\n"
        f"Nama yang diwajibkan: {FINAL_WORKBOOK_NAME}\n"
        f"Lokasi yang diperiksa: {script_dir} dan {script_dir / 'Data'}\n"
        "Pastikan nama file dan ekstensi .xlsx sama persis."
    )


# ---------------------------------------------------------------------
# 3. MEMBACA DAN MEMVALIDASI DATA MENTAH
# ---------------------------------------------------------------------

def load_and_validate_data(file_excel: Path) -> pd.DataFrame:
    """Baca Data_Mentah, validasi pasangan, lalu hitung ulang selisih."""
    try:
        data = pd.read_excel(file_excel, sheet_name=SHEET_DATA)
    except ValueError as exc:
        raise ValueError(
            f"Sheet '{SHEET_DATA}' tidak ditemukan di {file_excel.name}."
        ) from exc
    except ImportError as exc:
        raise ImportError(
            "Library pembaca Excel belum tersedia. Jalankan:\n"
            "python -m pip install pandas openpyxl"
        ) from exc

    data.columns = [str(column).strip() for column in data.columns]
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(
            "Kolom wajib tidak ditemukan: " + ", ".join(missing_columns) + "\n"
            f"Kolom yang tersedia: {list(data.columns)}"
        )

    # Pastikan kolom Run dan dua kolom latensi benar-benar numerik.
    for column in REQUIRED_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    missing_counts = data[REQUIRED_COLUMNS].isna().sum()
    if missing_counts.any():
        details = ", ".join(
            f"{column}: {int(count)}" 
            for column, count in missing_counts.items() if count > 0
        )
        raise ValueError(
            "Ada data kosong atau bukan angka pada kolom wajib. "
            f"Periksa workbook. Detail: {details}"
        )

    numeric_values = data[REQUIRED_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(numeric_values).all():
        raise ValueError("Data mengandung nilai tak hingga atau tidak valid.")

    if len(data) != EXPECTED_N:
        raise ValueError(
            f"Jumlah pengukuran harus tepat {EXPECTED_N} pasangan, "
            f"tetapi workbook berisi {len(data)} baris data. "
            "Pastikan workbook final yang benar digunakan."
        )

    # Run harus berupa bilangan bulat 1..30 tanpa duplikasi.
    run_values = data["Run"].to_numpy(dtype=float)
    if not np.all(np.equal(run_values, np.floor(run_values))):
        raise ValueError("Kolom Run harus berisi bilangan bulat.")

    data["Run"] = data["Run"].astype(int)
    if data["Run"].duplicated().any():
        duplicate_runs = data.loc[data["Run"].duplicated(), "Run"].tolist()
        raise ValueError(f"Nomor Run duplikat ditemukan: {duplicate_runs}")

    expected_runs = list(range(1, EXPECTED_N + 1))
    if sorted(data["Run"].tolist()) != expected_runs:
        raise ValueError(
            "Nomor Run harus lengkap dari 1 sampai 30 tanpa nomor yang hilang. "
            f"Nomor yang ditemukan: {sorted(data['Run'].tolist())}"
        )

    # Urutkan berdasarkan Run agar pasangan tetap sejajar meskipun baris Excel dipindah.
    data = data.sort_values("Run").reset_index(drop=True)

    if (data["Tanpa_Index_ms"] <= 0).any():
        raise ValueError("Semua latensi Tanpa_Index_ms harus lebih besar dari nol.")
    if (data["Dengan_BTree_Index_ms"] <= 0).any():
        raise ValueError("Semua latensi Dengan_BTree_Index_ms harus lebih besar dari nol.")

    # Hitung ulang selisih dari dua kolom sumber. Tidak bergantung pada nilai/formula lama.
    calculated_difference = (
        data["Tanpa_Index_ms"] - data["Dengan_BTree_Index_ms"]
    )

    # Jika kolom selisih tersimpan di workbook, bandingkan untuk mendeteksi ketidaksesuaian.
    if "Selisih_d_ms" in data.columns:
        saved_difference = pd.to_numeric(data["Selisih_d_ms"], errors="coerce")
        comparable = saved_difference.notna()
        if comparable.any() and not np.allclose(
            saved_difference.loc[comparable].to_numpy(dtype=float),
            calculated_difference.loc[comparable].to_numpy(dtype=float),
            rtol=1e-8,
            atol=1e-10,
        ):
            warnings.warn(
                "Kolom Selisih_d_ms pada Excel berbeda dari hasil hitung ulang. "
                "Analisis akan memakai selisih dari dua kolom latensi sumber.",
                RuntimeWarning,
            )

    data["Selisih_d_ms"] = calculated_difference
    return data


# ---------------------------------------------------------------------
# 4. STATISTIK DESKRIPTIF SELISIH BERPASANGAN
# ---------------------------------------------------------------------

def calculate_descriptive_results(data: pd.DataFrame) -> dict[str, Any]:
    differences = data["Selisih_d_ms"].astype(float)
    n = len(differences)

    q1 = float(differences.quantile(0.25, interpolation="linear"))
    median = float(differences.median())
    q3 = float(differences.quantile(0.75, interpolation="linear"))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    outlier_mask = (differences < lower_fence) | (differences > upper_fence)
    outlier_runs = data.loc[outlier_mask, "Run"].astype(int).tolist()

    mean_without = float(data["Tanpa_Index_ms"].mean())
    mean_with = float(data["Dengan_BTree_Index_ms"].mean())
    mean_difference = float(differences.mean())
    sd_difference = float(differences.std(ddof=1))

    if mean_without <= 0 or mean_with <= 0:
        raise ValueError("Mean latensi harus positif untuk menghitung speedup.")
    if sd_difference <= 0 or not math.isfinite(sd_difference):
        raise ValueError("SD selisih harus positif dan valid untuk analisis inferensial.")

    pearson_skewness = float(skew(differences, bias=False))
    bowley_skewness = float((q3 + q1 - 2 * median) / iqr) if iqr > 0 else float("nan")

    return {
        "n": n,
        "mean_without": mean_without,
        "mean_with": mean_with,
        "mean_difference": mean_difference,
        "median_difference": median,
        "sd_difference": sd_difference,
        "min_difference": float(differences.min()),
        "max_difference": float(differences.max()),
        "skewness_difference": pearson_skewness,
        "bowley_skewness_difference": bowley_skewness,
        "q1_difference": q1,
        "q3_difference": q3,
        "iqr_difference": iqr,
        "lower_fence_difference": lower_fence,
        "upper_fence_difference": upper_fence,
        "outlier_count_difference": int(outlier_mask.sum()),
        "outlier_runs_difference": outlier_runs,
        "positive_difference_count": int((differences > 0).sum()),
        "zero_difference_count": int((differences == 0).sum()),
        "negative_difference_count": int((differences < 0).sum()),
        "latency_reduction_percent": (mean_difference / mean_without) * 100,
        "speedup": mean_without / mean_with,
    }


# ---------------------------------------------------------------------
# 5. UJI NORMALITAS SHAPIRO-WILK
# ---------------------------------------------------------------------

def run_shapiro_test(differences: pd.Series) -> dict[str, Any]:
    if not 3 <= len(differences) <= 5000:
        raise ValueError("Shapiro-Wilk memerlukan 3 sampai 5.000 observasi.")

    statistic, p_value = shapiro(differences)
    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "normality_met": bool(p_value > ALPHA),
    }


# ---------------------------------------------------------------------
# 6. PAIRED T-TEST SATU ARAH (UJI UTAMA SEMENTARA)
# ---------------------------------------------------------------------

def run_paired_t_test(data: pd.DataFrame) -> dict[str, Any]:
    # d = Tanpa Index - Dengan B-Tree Index.
    # H1: mean(d) > 0, sehingga alternative='greater' (right-tailed).
    result = ttest_rel(
        data["Tanpa_Index_ms"],
        data["Dengan_BTree_Index_ms"],
        alternative="greater",
    )

    n = len(data)
    degrees_freedom = n - 1
    t_statistic = float(result.statistic)
    p_value = float(result.pvalue)
    critical_value = float(t.ppf(1 - ALPHA, degrees_freedom))

    if not math.isfinite(t_statistic) or not math.isfinite(p_value):
        raise ValueError("Paired t-test menghasilkan nilai tidak valid; periksa data selisih.")

    decision = "H0 ditolak" if p_value < ALPHA else "H0 tidak dapat ditolak"
    return {
        "t_statistic": t_statistic,
        "df": degrees_freedom,
        "p_value": p_value,
        "critical_value_one_tailed": critical_value,
        "decision": decision,
        "significant": bool(p_value < ALPHA),
        "critical_rule_met": bool(t_statistic > critical_value),
    }


# ---------------------------------------------------------------------
# 7. WILCOXON SIGNED-RANK (UJI PEMBANDING / SENSITIVITAS)
# ---------------------------------------------------------------------

def run_wilcoxon_test(differences: pd.Series) -> dict[str, Any]:
    values = differences.to_numpy(dtype=float)
    if np.all(values == 0):
        raise ValueError("Seluruh selisih bernilai nol; Wilcoxon tidak dapat dijalankan.")

    absolute_values = np.abs(values[values != 0])
    has_ties = len(np.unique(absolute_values)) < len(absolute_values)
    has_zeros = bool(np.any(values == 0))

    # Exact sesuai untuk data saat ini (tanpa nol dan tanpa ties pada |d|).
    # Jika ada nol atau ties, gunakan pendekatan normal agar p-value tidak
    # diklaim exact pada kondisi yang tidak mendukung perhitungan exact standar.
    wilcoxon_method = "approx" if (has_ties or has_zeros) else "exact"

    result = wilcoxon(
        values,
        zero_method="wilcox",
        correction=False,
        alternative="greater",
        method=wilcoxon_method,
    )

    p_value = float(result.pvalue)
    statistic = float(result.statistic)
    if not math.isfinite(p_value) or not math.isfinite(statistic):
        raise ValueError("Wilcoxon menghasilkan nilai tidak valid; periksa selisih.")

    return {
        "w_statistic": statistic,
        "p_value": p_value,
        "method": wilcoxon_method,
        "has_ties": has_ties,
        "has_zeros": has_zeros,
        "decision": "Signifikan" if p_value < ALPHA else "Tidak signifikan",
        "significant": bool(p_value < ALPHA),
    }


# ---------------------------------------------------------------------
# 8. EFFECT SIZE DAN CI 95% UNTUK MEAN DIFFERENCE
# ---------------------------------------------------------------------

def calculate_effect_and_ci(differences: pd.Series) -> dict[str, Any]:
    n = len(differences)
    degrees_freedom = n - 1
    mean_difference = float(differences.mean())
    sd_difference = float(differences.std(ddof=1))

    if sd_difference <= 0:
        raise ValueError("SD selisih nol; Cohen's dz dan CI tidak dapat dihitung.")

    standard_error = sd_difference / math.sqrt(n)
    t_critical_two_tailed = float(t.ppf(1 - ALPHA / 2, degrees_freedom))
    margin_error = t_critical_two_tailed * standard_error

    return {
        "cohens_dz": mean_difference / sd_difference,
        "standard_error_difference": standard_error,
        "t_critical_two_tailed_95": t_critical_two_tailed,
        "margin_error_95": margin_error,
        "ci95_lower_mean_difference": mean_difference - margin_error,
        "ci95_upper_mean_difference": mean_difference + margin_error,
    }


# ---------------------------------------------------------------------
# 9. MENAMPILKAN HASIL ANALISIS
# ---------------------------------------------------------------------

def print_results(
    file_excel: Path,
    descriptive: dict[str, Any],
    shapiro_result: dict[str, Any],
    ttest_result: dict[str, Any],
    wilcoxon_result: dict[str, Any],
    effect_ci: dict[str, Any],
) -> None:
    print("=" * 76)
    print("ANALISIS STATISTIK INFERENSIAL - TOPIK 02")
    print(PROJECT_TITLE)
    print("=" * 76)
    print(f"Workbook                  : {file_excel}")
    print(f"Sheet                     : {SHEET_DATA}")
    print(f"Jumlah pasangan           : {descriptive['n']}")

    print("\nRINGKASAN DATA BERPASANGAN")
    print(f"Mean tanpa index          : {descriptive['mean_without']:.8f} ms")
    print(f"Mean dengan index         : {descriptive['mean_with']:.8f} ms")
    print(f"Mean selisih (d)          : {descriptive['mean_difference']:.8f} ms")
    print(f"Median selisih             : {descriptive['median_difference']:.8f} ms")
    print(f"SD selisih                 : {descriptive['sd_difference']:.8f} ms")
    print(f"Minimum selisih            : {descriptive['min_difference']:.8f} ms")
    print(f"Maksimum selisih           : {descriptive['max_difference']:.8f} ms")
    print(f"Skewness sampel selisih    : {descriptive['skewness_difference']:.6f}")
    print(f"Bowley skewness            : {descriptive['bowley_skewness_difference']:.6f}")
    print(f"Q1 / Q3 selisih            : {descriptive['q1_difference']:.8f} / {descriptive['q3_difference']:.8f} ms")
    print(f"IQR selisih                : {descriptive['iqr_difference']:.8f} ms")
    print(f"Batas outlier IQR          : {descriptive['lower_fence_difference']:.8f} s.d. {descriptive['upper_fence_difference']:.8f} ms")
    print(f"Jumlah kandidat outlier    : {descriptive['outlier_count_difference']}")
    print(f"Run kandidat outlier       : {descriptive['outlier_runs_difference']}")
    print(f"Selisih positif/nol/negatif: {descriptive['positive_difference_count']}/"
          f"{descriptive['zero_difference_count']}/{descriptive['negative_difference_count']}")
    print(f"Penurunan latensi          : {descriptive['latency_reduction_percent']:.4f}%")
    print(f"Speedup                    : {descriptive['speedup']:.4f} kali")

    print("\nUJI NORMALITAS SHAPIRO-WILK (PADA SELISIH PASANGAN)")
    print(f"Statistik W                : {shapiro_result['statistic']:.8f}")
    print(f"P-value                    : {shapiro_result['p_value']:.10g}")
    if shapiro_result["normality_met"]:
        print(f"Kesimpulan                 : Tidak ada bukti cukup untuk menolak normalitas pada alpha {ALPHA:.2f}.")
    else:
        print("Kesimpulan                 : Distribusi selisih menyimpang dari normalitas (p < alpha).")

    print("\nUJI UTAMA SEMENTARA: ONE-TAILED PAIRED T-TEST")
    print("Definisi selisih           : d = Tanpa Index - Dengan B-Tree Index")
    print("H0                         : mean(d) <= 0")
    print("H1                         : mean(d) > 0")
    print(f"t-hitung                   : {ttest_result['t_statistic']:.8f}")
    print(f"t-kritis (right-tailed)    : {ttest_result['critical_value_one_tailed']:.8f}")
    print(f"Derajat kebebasan (df)     : {ttest_result['df']}")
    print(f"P-value satu arah          : {ttest_result['p_value']:.10g}")
    print(f"Keputusan                  : {ttest_result['decision']}")
    print(f"Aturan t > t-kritis        : {ttest_result['critical_rule_met']}")

    print("\nUJI PEMBANDING: WILCOXON SIGNED-RANK (SATU ARAH)")
    print(f"Statistik W+               : {wilcoxon_result['w_statistic']:.8f}")
    print(f"P-value satu arah          : {wilcoxon_result['p_value']:.10g}")
    print(f"Metode perhitungan         : {wilcoxon_result['method']}")
    print(f"Ada ties pada |d|          : {wilcoxon_result['has_ties']}")
    print(f"Ada selisih nol            : {wilcoxon_result['has_zeros']}")
    print(f"Keputusan                  : {wilcoxon_result['decision']}")

    print("\nEFFECT SIZE DAN CI 95% MEAN DIFFERENCE")
    print(f"Cohen's dz                 : {effect_ci['cohens_dz']:.8f}")
    print(f"Standard Error             : {effect_ci['standard_error_difference']:.8f} ms")
    print(f"t-kritis CI dua arah       : {effect_ci['t_critical_two_tailed_95']:.8f}")
    print(f"Margin of Error            : {effect_ci['margin_error_95']:.8f} ms")
    print(f"CI 95% batas bawah         : {effect_ci['ci95_lower_mean_difference']:.8f} ms")
    print(f"CI 95% batas atas          : {effect_ci['ci95_upper_mean_difference']:.8f} ms")

    print("\nCATATAN METODOLOGIS")
    print("- Normalitas diperiksa pada selisih pasangan, bukan dua kolom mentah secara terpisah.")
    print("- Paired t-test dipertahankan sebagai uji utama sementara sesuai petunjuk khusus Topik 02.")
    print("- Shapiro-Wilk menunjukkan penyimpangan normalitas; hasil t-test harus ditafsirkan hati-hati.")
    print("- Wilcoxon digunakan sebagai pembanding, bukan sebagai uji yang bebas asumsi.")
    print("- Simetri distribusi selisih untuk interpretasi lokasi Wilcoxon perlu dinilai secara substantif/visual.")
    print("- Cohen's dz dan CI 95% di atas berbasis mean difference dan Paired t-test.")
    print("- Kandidat outlier tidak dihapus otomatis; periksa penyebab eksperimennya.")
    print("- Hasil berlaku pada skenario dan kondisi eksperimen yang diuji.")
    print("=" * 76)


# ---------------------------------------------------------------------
# 10. MENYIMPAN DATA DAN RINGKASAN
# ---------------------------------------------------------------------

def save_results(
    script_dir: Path,
    data: pd.DataFrame,
    file_excel: Path,
    descriptive: dict[str, Any],
    shapiro_result: dict[str, Any],
    ttest_result: dict[str, Any],
    wilcoxon_result: dict[str, Any],
    effect_ci: dict[str, Any],
) -> Path:
    output_dir = script_dir / OUTPUT_FOLDER_NAME
    output_dir.mkdir(parents=True, exist_ok=True)

    export_columns = [
        "Run",
        "Tanpa_Index_ms",
        "Dengan_BTree_Index_ms",
        "Selisih_d_ms",
    ]
    data[export_columns].to_csv(
        output_dir / CSV_OUTPUT_NAME,
        index=False,
        float_format="%.8f",
        encoding="utf-8-sig",
    )

    summary = f"""HASIL ANALISIS STATISTIK INFERENSIAL
TOPIK 02: PENGARUH B-TREE INDEX TERHADAP LATENSI QUERY

SUMBER DATA
Workbook: {file_excel.name}
Sheet: {SHEET_DATA}
Jumlah pasangan: {descriptive['n']}
Alpha: {ALPHA}

DEFINISI SELISIH DAN HIPOTESIS
Selisih d = Tanpa_Index_ms - Dengan_BTree_Index_ms
H0: mean(d) <= 0
H1: mean(d) > 0
Arah pengujian: satu arah kanan (right-tailed)

RINGKASAN DATA BERPASANGAN
Mean tanpa index: {descriptive['mean_without']:.8f} ms
Mean dengan B-Tree Index: {descriptive['mean_with']:.8f} ms
Mean selisih: {descriptive['mean_difference']:.8f} ms
Median selisih: {descriptive['median_difference']:.8f} ms
SD selisih: {descriptive['sd_difference']:.8f} ms
Minimum selisih: {descriptive['min_difference']:.8f} ms
Maksimum selisih: {descriptive['max_difference']:.8f} ms
Skewness sampel selisih: {descriptive['skewness_difference']:.8f}
Bowley skewness: {descriptive['bowley_skewness_difference']:.8f}
Q1 selisih: {descriptive['q1_difference']:.8f} ms
Q3 selisih: {descriptive['q3_difference']:.8f} ms
IQR selisih: {descriptive['iqr_difference']:.8f} ms
Batas bawah outlier IQR: {descriptive['lower_fence_difference']:.8f} ms
Batas atas outlier IQR: {descriptive['upper_fence_difference']:.8f} ms
Jumlah kandidat outlier: {descriptive['outlier_count_difference']}
Run kandidat outlier: {descriptive['outlier_runs_difference']}
Jumlah selisih positif/nol/negatif: {descriptive['positive_difference_count']}/{descriptive['zero_difference_count']}/{descriptive['negative_difference_count']}
Penurunan latensi berdasarkan rasio mean: {descriptive['latency_reduction_percent']:.6f}%
Speedup berdasarkan rasio mean: {descriptive['speedup']:.6f} kali

UJI NORMALITAS SHAPIRO-WILK (PADA SELISIH PASANGAN)
Statistik W: {shapiro_result['statistic']:.10g}
P-value: {shapiro_result['p_value']:.10g}
Kesimpulan: {'Tidak ada bukti cukup untuk menolak normalitas' if shapiro_result['normality_met'] else 'Distribusi selisih menyimpang dari normalitas'} pada alpha {ALPHA}.

UJI UTAMA SEMENTARA: ONE-TAILED PAIRED T-TEST
t-hitung: {ttest_result['t_statistic']:.10g}
t-kritis satu arah kanan: {ttest_result['critical_value_one_tailed']:.10g}
df: {ttest_result['df']}
p-value satu arah: {ttest_result['p_value']:.10g}
Keputusan: {ttest_result['decision']}
Aturan t-hitung > t-kritis terpenuhi: {ttest_result['critical_rule_met']}

UJI PEMBANDING: WILCOXON SIGNED-RANK
Statistik W+: {wilcoxon_result['w_statistic']:.10g}
p-value satu arah: {wilcoxon_result['p_value']:.10g}
Metode perhitungan: {wilcoxon_result['method']}
Ada ties pada nilai absolut selisih: {wilcoxon_result['has_ties']}
Ada selisih nol: {wilcoxon_result['has_zeros']}
Keputusan: {wilcoxon_result['decision']}

EFFECT SIZE DAN CI 95% MEAN DIFFERENCE
Cohen's dz: {effect_ci['cohens_dz']:.10g}
Standard Error: {effect_ci['standard_error_difference']:.10g} ms
t-kritis CI dua arah: {effect_ci['t_critical_two_tailed_95']:.10g}
Margin of Error: {effect_ci['margin_error_95']:.10g} ms
CI 95% batas bawah: {effect_ci['ci95_lower_mean_difference']:.10g} ms
CI 95% batas atas: {effect_ci['ci95_upper_mean_difference']:.10g} ms

CATATAN METODOLOGIS
1. Paired t-test dipertahankan sebagai uji utama sementara sesuai petunjuk khusus Topik 02.
2. Shapiro-Wilk menunjukkan penyimpangan normalitas selisih; hasil t-test perlu ditafsirkan hati-hati.
3. Wilcoxon merupakan uji pembanding dan bukan uji yang bebas asumsi.
4. Distribusi selisih sangat perlu diperiksa dari sisi kemencengan dan simetri sebelum menafsirkan Wilcoxon sebagai uji lokasi.
5. Cohen's dz dan CI 95% di atas merupakan ukuran berbasis mean difference/Paired t-test.
6. Tidak ada outlier yang dihapus otomatis. Kandidat outlier perlu ditelusuri berdasarkan catatan eksperimen.
7. Kesimpulan dibatasi pada dataset, DBMS, query, perangkat, dan prosedur pengujian yang digunakan.
"""

    (output_dir / TXT_OUTPUT_NAME).write_text(summary, encoding="utf-8")
    return output_dir


# ---------------------------------------------------------------------
# 11. PROGRAM UTAMA
# ---------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analisis inferensial 30 pasangan latensi query tanpa dan dengan B-Tree Index."
    )
    parser.add_argument(
        "--excel",
        help=(
            "Path workbook Excel. Jika tidak diisi, script mencari "
            f"'{FINAL_WORKBOOK_NAME}' di folder script atau subfolder Data."
        ),
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent

    try:
        file_excel = resolve_excel_file(script_dir, args.excel)
        data = load_and_validate_data(file_excel)

        descriptive = calculate_descriptive_results(data)
        differences = data["Selisih_d_ms"]

        shapiro_result = run_shapiro_test(differences)
        ttest_result = run_paired_t_test(data)
        wilcoxon_result = run_wilcoxon_test(differences)
        effect_ci = calculate_effect_and_ci(differences)

        print_results(
            file_excel,
            descriptive,
            shapiro_result,
            ttest_result,
            wilcoxon_result,
            effect_ci,
        )

        output_dir = save_results(
            script_dir,
            data,
            file_excel,
            descriptive,
            shapiro_result,
            ttest_result,
            wilcoxon_result,
            effect_ci,
        )

        print("\nHASIL ANALISIS BERHASIL DISIMPAN")
        print(f"Folder output: {output_dir}")
        print(f"- {CSV_OUTPUT_NAME}")
        print(f"- {TXT_OUTPUT_NAME}")
        return 0

    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
