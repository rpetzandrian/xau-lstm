# CLAUDE.md

Konteks arsitektur proyek untuk Claude Code. Baca bagian ini dulu sebelum
bikin/edit kode — bagian konvensi, gotcha, dan command menyusul belakangan.

## Filosofi arsitektur

Pipeline linear dengan satu tanggung jawab per folder, dan tiap folder
dipetakan 1:1 ke satu subbab Bab III proposal. Tujuannya: kode bisa
ditelusuri balik ke metodologi tanpa loncat-loncat, dan tiap tahap bisa
dijalankan/didemokan terpisah lewat `main.py --stage <nama>`.

## Peta modul

| Folder / file                     | Bab Proposal                   | Tanggung jawab                                              |
|------------------------------------|----------------------------------|----------------------------------------------------------------|
| `config.py`                        | -                                 | Satu-satunya sumber konstanta (path, tanggal, rasio, bounds)   |
| `wording.yaml`                     | -                                 | Satu-satunya sumber teks tabel & grafik Bab IV (`make laporan`) |
| `src/data_collection/`             | 3.2 Pengumpulan Dataset          | `price_fetcher.py` (yfinance OHLCV), `macro_fetcher.py` (FRED) |
| `src/preprocessing/`               | 3.3 Preprocessing Data           | `cleaning.py`, `splitting.py`, `scaling.py`                    |
| `src/features/`                    | 3.4 Feature Engineering          | `technical_indicators.py`, `fibonacci.py`, `macro_features.py`, `sequence_builder.py` |
| `src/models/lstm_model.py`         | 3.5 Model LSTM                   | `build_lstm_model()`, `train_model()`                          |
| `src/optimization/`                | 3.6 Optimasi Hyperparameter      | `base_optimizer.py` (interface), `pso.py`, `de.py`, `objective.py` (RMSE validasi bersama) |
| `src/evaluation/`                  | 3.7 & 3.8 Simulasi & Evaluasi     | `metrics.py`, `trading_simulation.py`, `plots.py`, `tables.py`, `segmentation.py`, `window_diagnostic.py` |
| `src/utils/`                       | -                                 | `logger.py` (logging terpusat), `run_store.py` (folder & log per run latihan), `wording.py` (pembaca `wording.yaml`) |
| `main.py`                          | -                                 | Orkestrator: memanggil tahap-tahap di atas lewat `--stage`     |
| `Makefile`                         | -                                 | Pintasan perintah (`make fetch`, `make features`, `make baseline`, ...) |

## Alur data antar modul

```
data/raw/*.csv                              (Bab 3.2, via data_collection/)
      │  pd.DataFrame (datetime index, OHLCV + kolom makro mentah)
      ▼
src/preprocessing/cleaning.py  (forward fill bar hilang di jam pasar buka)
      │  pd.DataFrame H1 bersih (bar pasar tutup TIDAK diisi)
      ▼
src/features/  (technical_indicators → fibonacci → macro_features)
      │  pd.DataFrame fitur di atas deret UTUH (sebelum split) → features.csv
      ▼
src/preprocessing/  (splitting 60/20/20 → scaling, MinMax di-fit di train saja)
      ▼
src/features/sequence_builder.py
      │  np.ndarray 3D: X (batch, timesteps=115, n_features), y (batch, 24) = return t+1..t+24
      │  + anchor_prices/anchor_times per jendela → data/processed/dataset.npz
      ▼
src/models/lstm_model.py  (build_lstm_model → train_model)
      │  keras.Model terlatih + history
      ▼
src/optimization/  (pso.py / de.py, masing-masing lewat base_optimizer.py)
      │  dict hyperparameter terbaik {units, dropout, learning_rate}
      │  → dipakai ulang untuk build_lstm_model() versi final
      ▼
src/evaluation/  (metrics.py → trading_simulation.py)
      │  dict metrik {MAE, RMSE, MAPE, R2} + dict {wins, losses, win_rate}
      ▼
results/  (models/, figures/, logs/)
```

`main.py` tidak memuat logic sendiri — perannya cuma memanggil fungsi di
`src/` sesuai urutan di atas, per tahap (`fetch_data`, `build_features`,
`train_baseline`, `optimize_pso`, `optimize_de`, `screen_pso`, `screen_de`,
`confirm_pso`, `confirm_de`, `evaluate`, `segment`, `ablation`, `horizon`,
`window_search`, `window_diagnostic`, `figures`, `tables`).

## Keputusan desain yang perlu diketahui

- **`config.py` sebagai single source of truth**: semua modul di `src/`
  menerima nilai (units, dropout, rentang tanggal, dst) sebagai parameter
  fungsi, bukan membaca konstanta sendiri — supaya satu perubahan di
  `config.py` konsisten ke seluruh pipeline.
- **`BaseOptimizer` sebagai kontrak bersama untuk PSO & DE**: keduanya
  menerima `objective_fn` (callable yang mengembalikan skor RMSE) dan
  `bounds` (dict rentang pencarian), lalu mengembalikan struktur yang
  sama — dict hyperparameter terbaik. Ini yang membuat `main.py` bisa
  memanggil `PSOOptimizer` dan `DEOptimizer` dengan cara identik untuk
  perbandingan Bab 3.6.1 vs 3.6.2.
- **`main.py` sebagai tipis orkestrator (thin orchestrator)**: logic berat
  selalu ada di `src/`, bukan di `main.py`, supaya tiap fungsi gampang
  diuji terpisah dari alur CLI-nya.