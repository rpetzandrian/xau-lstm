import os
from pathlib import Path

from dotenv import load_dotenv

# --------------------------------------------------------------------------
# Path
# --------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

RESULTS_DIR = ROOT_DIR / "results"
MODELS_DIR = RESULTS_DIR / "models"
FIGURES_DIR = RESULTS_DIR / "figures"
LOGS_DIR = RESULTS_DIR / "logs"

PRICE_RAW_CSV = RAW_DIR / "xauusd_raw.csv"
MACRO_RAW_CSV = RAW_DIR / "macro.csv"
DATASET_NPZ = PROCESSED_DIR / "dataset.npz"
WORDING_YAML = ROOT_DIR / "wording.yaml"  # semua teks tabel & grafik Bab IV

# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
TICKER = "GC=F" 
INTERVAL = "1h"

START_DATE = "2024-06-25"
END_DATE = None 

FRED_SERIES = {
    "DTWEXBGS": "dxy",
    "DFF": "fed_funds",
    "CPIAUCSL": "cpi",
}

CPI_SERIES_ID = "CPIAUCSL"
CPI_VINTAGES_CSV = RAW_DIR / "cpi_vintages.csv"

MACRO_START_DATE = "2023-01-01"  

load_dotenv(ROOT_DIR / ".env")
FRED_API_KEY = os.getenv("FRED_API_KEY") or None

# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
MARKET_TZ = "America/New_York"
MARKET_DAILY_CLOSE_HOUR = 17
MARKET_DAILY_REOPEN_HOUR = 18
MAX_FFILL_BARS = 12  

PRICE_CLEAN_CSV = PROCESSED_DIR / "xauusd_clean.csv"

TRAIN_RATIO = 0.60
VAL_RATIO = 0.20
TEST_RATIO = 0.20

TARGET_COLUMN = "close"
FEATURE_RANGE = (0.0, 1.0)  

# --------------------------------------------------------------------------
# Feature Engineering
# --------------------------------------------------------------------------
SEQUENCE_LENGTH = 115
FORECAST_HORIZON = 24
# Kandidat panjang window input untuk make window (1 hari trading = 23 bar H1):
# 1, 2, 3 hari, 1 minggu, 2 minggu. Dicari dengan konfigurasi baseline.
WINDOW_CANDIDATES = (23, 46, 69, 115, 230)
# make window-diag (tanpa pelatihan): uji sensitivitas memori & forget gate LSTM baseline.
WINDOW_DIAG_KEEP_STEPS = (1, 3, 6, 12, 23, 46, 69)  # jam terakhir yang dipertahankan
WINDOW_DIAG_LAST_STEPS = 24  # forget gate dirata-rata di langkah-langkah terakhir ini
WINDOW_DIAG_DECAY_HOURS = (12, 23, 46)  # sisa memori f^k yang dilaporkan

EMA_PERIOD = 10
RSI_PERIOD = 14

FIB_WINDOW_HOURS = 115  # swing 1 minggu trading, tetap meski SEQUENCE_LENGTH diganti
FIB_RATIOS = (0.0, 0.236, 0.382, 0.5, 0.618, 0.764, 1.0)

MACRO_DAILY_LAG_DAYS = 1  # DXY & FFR tanggal D baru dipakai mulai D+1 00:00 ET
FFR_CHANGE_DAYS = 30
CPI_RELEASE_TIME_ET = "08:30" 
CPI_SURPRISE_WINDOW = 3 

FEATURES_CSV = PROCESSED_DIR / "features.csv"

PRICE_TECH_FEATURES = ["ret_1h", "hl_range", "ema_gap", "rsi_14"]
FIB_FEATURES = [
    "fib_prox_000",
    "fib_prox_236",
    "fib_prox_382",
    "fib_prox_500",
    "fib_prox_618",
    "fib_prox_764",
    "fib_prox_1000",
]
MACRO_FEATURES = ["dxy_ret_1d", "ffr_change_30d", "cpi_surprise"]
FEATURE_COLUMNS = PRICE_TECH_FEATURES + FIB_FEATURES + MACRO_FEATURES

# Fitur makro yang dibatasi ke [0, 1] setelah MinMax (batas dari data latih).
CLIP_COLUMNS = ["dxy_ret_1d", "ffr_change_30d", "cpi_surprise"]

# --------------------------------------------------------------------------
# Data sekuensial
# --------------------------------------------------------------------------
TRAIN_STRIDE_HOURS = 1  # latih & validasi: jendela tumpang tindih
EVAL_STRIDE_HOURS = 24  # uji: jendela tidak tumpang tindih

# --------------------------------------------------------------------------
# LSTM baseline
# --------------------------------------------------------------------------
BASELINE_CONFIG = {
    "units": 50,
    "dropout": 0.2,
    "learning_rate": 1e-3,
}
EPOCHS = 100
BATCH_SIZE = 32
EARLY_STOPPING_PATIENCE = 10
RANDOM_SEED = 1  # dipakai semua model supaya hasil bisa direproduksi

RUNS_DIR = MODELS_DIR
RUNS_LOG = LOGS_DIR / "runs.csv"

# Ablasi (RM 1 & H1): hyperparameter baseline, hanya fiturnya yang berbeda.
ABLATION_FEATURE_SETS = {
    "A0": PRICE_TECH_FEATURES,
    "A1": PRICE_TECH_FEATURES + FIB_FEATURES,
    "A2": PRICE_TECH_FEATURES + MACRO_FEATURES,
    "A3": FEATURE_COLUMNS,
}

# Eksperimen tambahan (hyperparameter = run resmi EVAL_MODELS, model resmi tidak disentuh):
# - E1: target tiap horizon dibagi std-nya di data latih (tanpa dikurangi rata-rata)
#   supaya loss MSE tidak didominasi horizon jauh.
# - Horizon: model khusus t+1..t+HORIZON_EXPERIMENT, target = kolom awal dataset.npz.
HORIZON_EXPERIMENT = 12
EXPERIMENT_REPORT_HORIZONS = (1, 3, 6, 12, 24)  # horizon yang jadi kolom ringkasan

# --------------------------------------------------------------------------
# Optimasi hyperparameter (PSO & DE)
# --------------------------------------------------------------------------
HYPERPARAM_BOUNDS = {
    "units": (16, 128),
    "dropout": (0.0, 0.5),
    "learning_rate": (1e-4, 1e-2),
}
INT_HYPERPARAMS = ("units",)
LOG_HYPERPARAMS = ("learning_rate",)  # dicari di skala log10

# Anggaran sama untuk PSO & DE: 10 x (10 iterasi + 1 inisialisasi) = 110 evaluasi.
OPT_POPULATION_SIZE = 10
OPT_MAX_ITER = 10
OPT_EPOCHS = 15
OPT_EARLY_STOPPING_PATIENCE = 3

# Hasil tuning dua tahap (kombinasi #12, RMSE validasi model final terendah).
PSO_INERTIA = 0.9
PSO_COGNITIVE = 1.0
PSO_SOCIAL = 2.0
PSO_MAX_VELOCITY = 0.2


# Hasil tuning dua tahap: kombinasi #5 (setelan awal) tetap terbaik.
DE_MUTATION = 0.8
DE_CROSSOVER = 0.7


# Tuning parameter algoritma dua tahap (arahan pembimbing):
# 1) penyaringan: semua kombinasi, anggaran kecil, jendela latih dijarangkan;
# 2) konfirmasi: CONFIRM_TOP terbaik tiap algoritma, pencarian penuh (objektif resmi).
PSO_PARAM_GRID = [
    {"inertia": w, "cognitive": c1, "social": c2}
    for w in (0.4, 0.7, 0.9)  # Shi & Eberhart (1998)
    for c1, c2 in ((1.5, 1.5), (2.0, 2.0), (2.0, 1.0), (1.0, 2.0))
]
DE_PARAM_GRID = [
    {"mutation": f, "crossover": cr}
    for f in (0.5, 0.8, 1.0)  # Storn & Price (1997): F 0,5-1
    for cr in (0.3, 0.7, 0.9)
]
SCREEN_POPULATION_SIZE = 6
SCREEN_MAX_ITER = 5
SCREEN_TRAIN_STRIDE = 4  # 1 dari 4 jendela latih (jendela stride 1 tumpang tindih ±99%)
CONFIRM_TOP = 4

# Skor objektif PSO/DE disimpan di sini dan dipakai ulang antar run (deterministik).
OPT_CACHE_DIR = RESULTS_DIR / "optimization_cache"

# --------------------------------------------------------------------------
# Simulasi trading & evaluasi
# --------------------------------------------------------------------------
SIGNAL_THRESHOLD = 0.0 
RR_RATIOS = [1.0, 2.0] 

EVAL_MODELS = {
    "Baseline": "baseline",
    "LSTM-PSO": "lstm_pso",
    "LSTM-DE": "lstm_de",
}
