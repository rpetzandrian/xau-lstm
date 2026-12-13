# Perintah proyek XAU/USD LSTM. Jalankan `make` (atau `make help`) untuk daftar lengkap.
#
# Semua target cuma membungkus `uv run python main.py --stage <nama>` dan
# tool dev, supaya perintahnya pendek dan seragam. Logic tetap di src/.
#
# SENGAJA tidak ada target yang menghapus data/raw/: xauusd_raw.csv berisi bar
# yang sudah di luar jendela 730 hari Yahoo dan TIDAK bisa diunduh ulang.

PY   := uv run python

.DEFAULT_GOAL := help
.PHONY: help setup fetch features baseline pso de optimize screen-pso screen-de confirm-pso confirm-de train-all evaluate segment ablation e1 horizon window window-diag figures tables laporan \
        lint lint-fix check runs kaggle-bundle clean-results clean-processed clean-cache

help: ## Tampilkan daftar perintah
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

# --- Setup ------------------------------------------------------------------

setup: ## Install dependensi (uv) + buat .env dari contoh bila belum ada
	@uv sync --extra dev
	@test -f .env || (cp .env.example .env && echo "  .env dibuat — isi FRED_API_KEY di dalamnya")

# --- Pipeline (urut sesuai Bab III) ----------------------------------------

fetch: ## 3.2  Update harga H1 (append-only) + unduh ulang FRED & vintage CPI
	@$(PY) main.py --stage fetch_data

features: ## 3.3-3.4  Cleaning -> fitur -> split -> scaling -> dataset.npz
	@$(PY) main.py --stage build_features

baseline: ## 3.5  Latih LSTM baseline (units 50, dropout 0.2, lr 0.001)
	@$(PY) main.py --stage train_baseline

pso: ## 3.6.1  Optimasi PSO lalu latih LSTM-PSO final (lama!)
	@$(PY) main.py --stage optimize_pso

de: ## 3.6.2  Optimasi DE lalu latih LSTM-DE final (lama!)
	@$(PY) main.py --stage optimize_de

optimize: pso de ## PSO lalu DE

screen-pso: ## Tuning tahap 1: penyaringan 12 kombinasi PSO (w, c1, c2), ±2,5 jam
	@$(PY) main.py --stage screen_pso

screen-de: ## Tuning tahap 1: penyaringan 9 kombinasi DE (F, CR), ±2 jam
	@$(PY) main.py --stage screen_de

confirm-pso: ## Tuning tahap 2: pencarian penuh 1 kombinasi PSO, mis. make confirm-pso RANK=1 (±2 jam)
	@$(PY) main.py --stage confirm_pso $(if $(RANK),--rank $(RANK))

confirm-de: ## Tuning tahap 2: pencarian penuh 1 kombinasi DE, mis. make confirm-de RANK=1 (±2 jam)
	@$(PY) main.py --stage confirm_de $(if $(RANK),--rank $(RANK))

train-all: baseline pso de ## Baseline, PSO, lalu DE berurutan

evaluate: ## 3.7-3.8  Bandingkan model di data uji + simulasi trading RR 1:1 & 1:2
	@$(PY) main.py --stage evaluate

segment: ## Bab IV  Segmentasi kondisi pasar data uji (naik/turun, volatilitas) + bias prediksi, tanpa latih
	@$(PY) main.py --stage segment

ablation: ## Bab IV  Ablasi fitur A0-A3 (kontribusi Fibonacci & makro, ±16 menit)
	@$(PY) main.py --stage ablation

e1: ## Eksperimen E1: target per horizon diskalakan std latih (3 model, ±10 menit), hasil di results/e1/
	@$(PY) main.py --stage e1

horizon: ## Eksperimen horizon: model khusus t+12 vs resmi t+24 (3 model, ±10 menit), hasil di results/horizon/
	@$(PY) main.py --stage horizon

window: ## Bab IV  Cari panjang window input (baseline, 5 kandidat, ±1 jam)
	@$(PY) main.py --stage window_search

window-diag: ## Bab IV  Diagnostik window: sensitivitas memori & forget gate LSTM baseline (tanpa latih, <1 menit)
	@$(PY) main.py --stage window_diagnostic

figures: ## Bab IV  Buat ulang 11 grafik skripsi ke results/figures/
	@$(PY) main.py --stage figures

tables: ## Bab IV  Tulis semua tabel Bab IV ke results/tables/ (CSV + semua_tabel.md)
	@$(PY) main.py --stage tables

laporan: figures tables ## Bab IV  Buat ulang semua grafik & tabel (setelah ubah wording.yaml), tanpa melatih ulang

# --- Kualitas kode ----------------------------------------------------------

lint: ## Cek kode dengan ruff
	@uv run ruff check .

lint-fix: ## Perbaiki otomatis temuan ruff yang aman
	@uv run ruff check --fix .

check: lint ## Lint (jalankan sebelum commit)

# --- Kaggle (GPU) -----------------------------------------------------------

kaggle-bundle: ## Bungkus kode + data (tanpa results/, .env) ke dist/ untuk diunggah sebagai Kaggle Dataset
	@mkdir -p dist && rm -f dist/xauusd-lstm-kaggle.zip
	@zip -qr dist/xauusd-lstm-kaggle.zip . -x ".venv/*" "results/*" "backups/*" "dist/*" ".env" \
		"*__pycache__/*" ".pytest_cache/*" ".ruff_cache/*" "*.DS_Store"
	@# Hasil penyaringan ikut (bila ada) supaya konfirmasi bisa dijalankan di Kaggle.
	@for d in results/tuning/pso_penyaringan results/tuning/de_penyaringan \
		results/models/screen_pso_*_search results/models/screen_de_*_search; do \
		[ -e "$$d" ] && zip -qr dist/xauusd-lstm-kaggle.zip "$$d"; done; true
	@echo "  -> dist/xauusd-lstm-kaggle.zip ($$(du -h dist/xauusd-lstm-kaggle.zip | cut -f1)); panduan: notebooks/kaggle.ipynb"
	@for a in pso de; do \
		if ls results/tuning/$${a}_penyaringan/*/summary.csv >/dev/null 2>&1; then \
			echo "     penyaringan $$a ikut"; else echo "     penyaringan $$a BELUM ada (konfirmasi $$a belum bisa di Kaggle)"; fi; done

# --- Hasil & kebersihan -----------------------------------------------------

runs: ## Tampilkan ringkasan semua run latihan (results/logs/runs.csv)
	@$(PY) -c "import pandas as pd, pathlib; p = pathlib.Path('results/logs/runs.csv'); \
print(pd.read_csv(p).to_string(index=False) if p.exists() else 'Belum ada run — jalankan make baseline')"

clean-results: ## Hapus semua hasil eksperimen (model, evaluasi, ablasi, window, tuning, grafik, tabel); data & cache aman
	@echo "  Akan dihapus : results/models/*, results/evaluation/, results/ablation/,"
	@echo "                 results/window_search/, results/window_diagnostic/, results/segment/, results/e1/, results/horizon/,"
	@echo "                 results/tuning/, results/tables/,"
	@echo "                 results/_uji/, results/figures/*, results/logs/runs.csv"
	@echo "  Tetap aman   : data/raw/, data/processed/, results/optimization_cache/"
	@echo "                 (hapus cache manual: rm -rf results/optimization_cache)"
	@if [ "$(YES)" != "1" ]; then \
		printf "  Lanjutkan? [y/N] "; read ans; \
		case "$$ans" in y|Y) ;; *) echo "  Dibatalkan, tidak ada yang dihapus."; exit 0;; esac; \
	fi; \
	find results/models results/figures -mindepth 1 -maxdepth 1 ! -name .gitkeep -exec rm -rf {} +; \
	rm -rf results/evaluation results/ablation results/window_search results/window_diagnostic results/segment results/e1 results/horizon results/tuning \
		results/tables results/_uji; \
	rm -f results/logs/runs.csv; \
	echo "  Hasil eksperimen dihapus. Mulai ulang dari: make baseline (atau make features bila data berubah)"

clean-processed: ## Hapus hasil olahan data/processed/ (bisa dibuat ulang: make features)
	@rm -f data/processed/*.csv data/processed/*.npz

clean-cache: ## Hapus cache Python, pytest, dan ruff
	@find . -name __pycache__ -type d -not -path "./.venv/*" -prune -exec rm -rf {} +
	@rm -rf .pytest_cache .ruff_cache
