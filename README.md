# XAU/USD LSTM — Prediksi Harga Emas Jangka Pendek

Tugas Akhir: prediksi harga emas (XAU/USD) jangka pendek dengan LSTM
multi-input — indikator teknikal, Fibonacci Retracement, dan variabel
makroekonomi — dengan optimasi hyperparameter memakai **PSO** dan **DE**.

- Arsitektur & pemetaan modul ke bab proposal: [`CLAUDE.md`](CLAUDE.md)

## Setup

Butuh [`uv`](https://docs.astral.sh/uv/) dan `make`. Python 3.12 diunduh otomatis oleh uv.

```bash
make setup    # uv sync --extra dev + buat .env dari .env.example
```

Lalu isi `FRED_API_KEY` di `.env` (gratis dari
<https://fredaccount.stlouisfed.org/apikeys>). Tanpa key, pengambilan data
makro dilewati, tapi `make features` butuh data makro yang sudah pernah diunduh.

## Perintah

Jalankan `make` untuk melihat daftar lengkap. Urutan normal:

```bash
make fetch       # 3.2      update harga H1 + data FRED
make features    # 3.3–3.4  cleaning → fitur → split → scaling → dataset.npz
make baseline    # 3.5      latih LSTM baseline
make pso         # 3.6.1    optimasi PSO + latih LSTM-PSO final
make de          # 3.6.2    optimasi DE + latih LSTM-DE final
make evaluate    # 3.7–3.8  metrik, grafik, simulasi trading
make ablation    # Bab IV   kontribusi kelompok fitur (A0–A3)
make window      # Bab IV   cari panjang window input (baseline)
make window-diag # Bab IV   diagnostik memori LSTM baseline (tanpa latih)
make segment     # Bab IV   segmentasi kondisi pasar data uji + bias prediksi (tanpa latih)
make horizon     # Eksperimen horizon: model khusus t+12 vs model resmi t+24
make screen-pso  # Bab IV   tuning tahap 1: penyaringan kombinasi PSO
make screen-de   # Bab IV   tuning tahap 1: penyaringan kombinasi DE
make confirm-pso RANK=1  # tuning tahap 2: konfirmasi penuh 1 kombinasi (RANK 1–4)
make confirm-de  RANK=1
make figures     # Bab IV   11 grafik skripsi
make tables      # Bab IV   semua tabel ke results/tables/ (CSV + semua_tabel.md)
make laporan     # Bab IV   figures + tables sekaligus (setelah mengubah wording.yaml) ke results/figures/
make runs        # lihat ringkasan semua run latihan
make kaggle-bundle  # bungkus kode + data untuk Kaggle (lihat bagian Kaggle)
```

| Perintah | Isi | Setara dengan |
| --- | --- | --- |
| `make setup` | Install dependensi, buat `.env` bila belum ada | `uv sync --extra dev` |
| `make fetch` | Tambah bar harga baru (append-only), unduh ulang seri FRED & vintage CPI | `main.py --stage fetch_data` |
| `make features` | Bersihkan harga, hitung fitur, split 60/20/20, MinMax, bentuk jendela | `main.py --stage build_features` |
| `make baseline` | Latih LSTM baseline + evaluasi di data uji | `main.py --stage train_baseline` |
| `make pso` / `make de` | Cari hyperparameter terbaik, lalu latih model final | `main.py --stage optimize_pso` / `optimize_de` |
| `make optimize` | PSO lalu DE | |
| `make evaluate` | Tabel MAE/RMSE/MAPE/R²/arah, grafik, simulasi trading untuk run terbaru tiap model | `main.py --stage evaluate` |
| `make figures` | Buat ulang 11 grafik skripsi (harga & periode, loss, konvergensi, aktual vs prediksi, RMSE per horizon, arah naik/turun, WinRate, ablasi, pencarian window, penyaringan & konfirmasi tuning PSO/DE) dari run terbaru | `main.py --stage figures` |
| `make tables` | Tulis semua tabel Bab IV (dataset, preprocessing, baseline, window, optimasi & tuning, evaluasi, trading, ablasi) ke `results/tables/`: satu CSV per tabel + `semua_tabel.md` berformat Indonesia + `README.md` indeks | `main.py --stage tables` |
| `make laporan` | `make figures` + `make tables`. Semua teks grafik & tabel (judul, kolom, label sumbu, legenda) ada di `wording.yaml`; ubah di sana lalu jalankan ini — tidak melatih ulang apa pun | |
| `make ablation` | Latih 4 kombinasi fitur (A0 harga+teknikal, A1 +Fibonacci, A2 +makro, A3 lengkap) dengan setting baseline | `main.py --stage ablation` |
| `make screen-pso` / `make screen-de` | Tuning tahap 1: semua kombinasi parameter (PSO 12, DE 9) dengan anggaran 6 × (5+1) dan 1/4 jendela latih, diurutkan dari skor | `main.py --stage screen_pso` / `screen_de` |
| `make confirm-pso RANK=k` / `make confirm-de RANK=k` | Tuning tahap 2: pencarian penuh (110 evaluasi) + model final untuk kombinasi peringkat k (1–4); jalankan satu per satu, tabel konfirmasi diperbarui tiap selesai. Skor kandidat di-cache di `results/optimization_cache/` | `main.py --stage confirm_pso --rank k` |
| `make horizon` | Eksperimen horizon: latih Baseline, LSTM-PSO, LSTM-DE (hyperparameter dari run resmi) dengan output t+1..t+12 (`HORIZON_EXPERIMENT`); dataset `dataset_h12.npz` = `dataset.npz` dengan target dipotong, jadi jendelanya identik. Metrik dibandingkan di horizon 1–12; trading untuk sinyal t+24 resmi, sinyal t+12 dari model resmi, dan model t+12. Run di `results/models/h12_*`; ringkasan + 3 grafik (`h1_perubahan_rmse.png`, `h2_arah_validasi.png`, `h3_winrate.png`, teks di `wording.yaml`) di `results/horizon/`; model resmi tidak tertimpa | `main.py --stage horizon` |
| `make window` | Latih baseline dengan window input 23/46/69/115/230 bar (anchor disamakan), pilih dari RMSE validasi | `main.py --stage window_search` |
| `make window-diag` | Sensitivitas memori & forget gate LSTM baseline pada data validasi, tanpa melatih. Hasil di `results/window_diagnostic/` | `main.py --stage window_diagnostic` |
| `make segment` | MAE & ketepatan arah data uji per kondisi pasar (naik/turun, volatilitas), komposisi arah per periode, dan bias prediksi; tanpa melatih. Hasil di `results/segment/` | `main.py --stage segment` |
| `make train-all` | Baseline, PSO, lalu DE | |
| `make runs` | Tabel ringkasan semua run dari `results/logs/runs.csv` | |
| `make lint` / `make lint-fix` | Cek / perbaiki otomatis dengan ruff | `uv run ruff check .` |
| `make check` | Lint | |
| `make clean-results` | Hapus semua hasil eksperimen (model, evaluasi, ablasi, grafik, `runs.csv`) setelah konfirmasi `[y/N]`; `data/` tidak disentuh. Lewati konfirmasi: `make clean-results YES=1` | |
| `make clean-processed` | Hapus `data/processed/` (bisa dibuat ulang dengan `make features`) | |
| `make clean-cache` | Hapus cache Python dan ruff | |

Seed acak ditetapkan sebagai konstanta `RANDOM_SEED = 1` di `config.py` dan dipakai sama untuk semua model.

> ⚠️ **Jangan hapus `data/raw/xauusd_raw.csv`.** Yahoo hanya melayani data H1
> ±730 hari terakhir, dan sebagian isi file ini sudah di luar jendela itu —
> tidak bisa diunduh ulang. `make fetch` hanya menambah bar baru, tidak pernah
> menimpa riwayat. Karena itu tidak ada target `make` yang menghapus `data/raw/`.

`make evaluate` memakai run TERBARU tiap model; model yang belum dilatih
dilewati. Prediksi naif (harga tetap) selalu ikut sebagai pembanding.

## Alur data & output

```
make fetch     → data/raw/xauusd_raw.csv       harga GC=F H1 (append-only)
               → data/raw/macro.csv            DXY (DTWEXBGS), FFR (DFF), CPI — mentah
               → data/raw/cpi_vintages.csv     riwayat rilis CPI (ALFRED)
make features  → data/processed/xauusd_clean.csv   harga bersih
               → data/processed/features.csv       semua fitur, deret utuh
               → data/processed/dataset.npz        X/y per split + anchor + parameter scaler
make baseline  → results/models/baseline/<waktu>/        model, history, metrik, prediksi
make pso / de  → results/models/<pso|de>_search/<waktu>/  riwayat konvergensi, semua evaluasi
               → results/models/lstm_<pso|de>/<waktu>/    model final
semua latihan  → results/logs/runs.csv                    satu baris per run
make evaluate  → results/evaluation/<waktu>/
                   comparison.csv          MAE/RMSE/MAPE/R² + directional accuracy per model
                   per_window.csv          metrik tiap jendela 24 jam
                   timeline.csv + actual_vs_predicted.png   garis aktual vs prediksi menerus
                   convergence.png         konvergensi PSO vs DE
                   trading_summary.csv     WinRate & expected value per model x RR
                   trades_<model>_rr<rr>.csv  detail tiap trade
make ablation  → results/models/ablation_A0..A3/<waktu>/  model tiap kombinasi fitur
               → results/ablation/<waktu>/summary.csv   perbandingan antar kombinasi fitur
make window    → results/models/window_<bar>/<waktu>/    baseline per panjang window
               → results/window_search/<waktu>/summary.csv
make horizon   → results/models/h12_*/<waktu>/           model khusus t+12
               → results/horizon/<waktu>/               ringkasan, trading, grafik
make segment   → results/segment/<waktu>/               segmentasi & bias
make window-diag → results/window_diagnostic/<waktu>/   sensitivitas & forget gate
make tables    → results/tables/                         semua tabel Bab IV
make figures   → results/figures/01..11_*.png            grafik skripsi (nama file tetap, ditimpa)
```

## Menjalankan ulang setelah ada perubahan

Pipeline linear dan tiap tahap hanya membaca file hasil tahap sebelumnya, jadi
pelatihan bisa diulang kapan saja dari tahap yang berubah:

| Yang diubah | Jalankan ulang dari |
| --- | --- |
| Data baru | `make fetch` → `make features` → latih ulang |
| Fitur, split, panjang jendela (`config.py` Bab 3.3–3.4) | `make features` → latih ulang |
| Hyperparameter baseline, epoch | `make baseline` |
| Ruang pencarian / parameter PSO-DE | `make pso` / `make de` |

- **Hasil bisa direproduksi**: seed tetap (`RANDOM_SEED` di `config.py`), jadi run ulang tanpa perubahan memberi
  hasil yang sama. Di PSO/DE, seed juga diset ulang tiap evaluasi kandidat.
- **Run lama tidak pernah ditimpa**: tiap run punya folder bertanggal sendiri,
  lengkap dengan `config.json` (hyperparameter, fitur, seed, hash dataset).
  Bandingkan semua run lewat `make runs`.

## Menjalankan di Kaggle (GPU)

Opsional, untuk mempercepat tuning. Semua hasil harus berasal dari **satu
lingkungan**: angka GPU berbeda tipis dari CPU Mac, jadi kalau memakai Kaggle,
ulang semua tahap di sana dan jangan campur dengan hasil Mac.

1. `make kaggle-bundle` → unggah `dist/xauusd-lstm-kaggle.zip` sebagai Dataset
   privat (tanpa `results/` dan `.env`).
2. Unggah `notebooks/kaggle.ipynb` sebagai notebook Kaggle, tambahkan dataset
   tadi sebagai input, pilih GPU T4 x2 dan Internet On.
3. Isi `TAHAP` (`uji` → `awal` → `penyaringan` → `konfirmasi` → `final`), lalu
   Save Version → Save & Run All. Tahap berikutnya memakai output versi
   sebelumnya sebagai input supaya `results/` dan cache skor berlanjut.

Di GPU, `set_seed` mengaktifkan operasi deterministik, dan cache skor diberi
akhiran nama GPU (mis. `_TeslaT4`) sehingga tidak tercampur dengan skor CPU.

## Keputusan data & metodologi

Ringkasan hal yang berbeda dari, atau lebih rinci dari, teks metodologi awal:

- **Sumber harga `GC=F`** (COMEX Gold Futures). Simbol spot `XAUUSD=X` sudah 404 di Yahoo.
- **DXY** memakai `DTWEXBGS` (Nominal Broad U.S. Dollar Index, The Fed) sebagai proksi.
- **Jam pasar tutup tidak diisi.** Jeda harian, akhir pekan, dan libur bukan data
  hilang; mengisinya menambah ±34% candle sintetis. Forward fill hanya untuk bar
  yang hilang di jam pasar buka (maks. 12 bar), dan bar isian ditandai `is_filled`.
- **Satuan "jam" = bar perdagangan.** Jendela input & swing Fibonacci 115 bar
  (= 1 minggu perdagangan), horizon 24 bar.
- **CPI memakai tanggal rilis asli (ALFRED, 08:30 ET) dan nilai rilis pertama**,
  bukan lag tetap — lag rilis ternyata 38–53 hari, dan CPI Okt 2025 tidak pernah
  dirilis. DXY/FFR tanggal D baru dipakai mulai D+1 00:00 ET.
- **Input harga berbentuk relatif** (`ret_1h`, `hl_range`, `ema_gap`), bukan level
  mentah — harga uji jauh di luar rentang latih, sehingga MinMax level mentah
  membuat 51–75% nilai uji keluar dari [0, 1].
- **Fibonacci proximity memakai jarak absolut** `|Close − Level| / Range`. Versi
  bertanda dari teks awal membuat 7 kolom identik setelah scaling (korelasi 1,0).
- **DXY & FFR masuk model sebagai perubahan**: `dxy_ret_1d` (% perubahan harian) dan
  `ffr_change_30d` (selisih FFR vs 30 hari sebelumnya, poin persen). Level FFR di
  periode uji seluruhnya di bawah minimum latih, dan DXY 30–45% di luar rentang.
- **Fitur makro dibatasi ke [0, 1] setelah MinMax** (`CLIP_COLUMNS`), dengan batas
  dari data latih saja — pengaman untuk nilai ekstrem seperti CPI surprise −1,08 pp
  di data uji (rentang latih −0,41..+0,20).
- **Target = return t+1..t+24**, dikonversi ke harga lewat `returns_to_price()`.
- **Learning rate dicari di skala log** oleh PSO & DE.
- **Simulasi trading**: entry di Close bar anchor; SL/TP yang tersentuh di candle
  yang sama dianggap SL duluan (konservatif, dihitung sebagai `ambiguous`);
  candle hasil forward fill tidak dipakai untuk eksekusi.

Masih terbuka (belum diputuskan):

- Sumber *forecast* untuk CPI surprise — sementara rata-rata MoM 3 rilis sebelumnya.
- Jarak stop loss minimum di simulasi trading.

## Struktur

```
config.py                  satu-satunya sumber konstanta
main.py                    orkestrator tipis (--stage)
Makefile                   pintasan perintah
src/
  data_collection/         3.2   price_fetcher, macro_fetcher
  preprocessing/           3.3   cleaning, splitting, scaling
  features/                3.4   technical_indicators, fibonacci, macro_features,
                                 sequence_builder
  models/lstm_model.py     3.5   build_lstm_model, train_model
  optimization/            3.6   base_optimizer, pso, de, objective
  evaluation/              3.7–3.8  metrics, trading_simulation, plots, tables,
                                 segmentation, window_diagnostic
  utils/                   logger, run_store, wording
wording.yaml               teks grafik & tabel Bab IV
data/{raw,processed}/      dataset (tidak di-commit)
results/                   hasil run (model, grafik, log, evaluasi, ablasi tidak di-commit)
notebooks/kaggle.ipynb     menjalankan tuning di Kaggle (GPU)
```
