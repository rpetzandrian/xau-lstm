# Tabel Bab IV

| File | Isi | Subbab | Sumber |
| --- | --- | --- | --- |
| `ringkasan_dataset.csv` | Ringkasan dataset | §4.2 | data/raw/ |
| `missing_value.csv` | Hasil penanganan missing value | §4.3.1 | data/raw/xauusd_raw.csv |
| `lubang_diisi.csv` | Daftar lubang yang diisi forward fill | §4.3.1 | data/raw/xauusd_raw.csv |
| `pembagian_data.csv` | Pembagian data kronologis | §4.3.2 | data/processed/features.csv |
| `di_luar_rentang.csv` | Proporsi nilai di luar [0, 1] setelah MinMax | §4.3.3 | data/processed/features.csv |
| `korelasi_fibonacci.csv` | Korelasi antar fitur Fibonacci (rumus absolut, dipakai) | §4.4.2 | data/processed/features.csv |
| `korelasi_fibonacci_bertanda.csv` | Korelasi antar fitur Fibonacci (rumus bertanda) | §4.4.2 | data/processed/features.csv |
| `dimensi_sekuensial.csv` | Dimensi data sekuensial | §4.4.4 | data/processed/dataset.npz |
| `baseline.csv` | Konfigurasi dan hasil baseline | §4.5.1 | results/models/baseline/20261010-132453 |
| `rmse_horizon_validasi.csv` | RMSE return baseline per horizon (validasi) | §4.5.1 | results/models/baseline/20261010-132453 |
| `window.csv` | Hasil pencarian panjang window input | §4.5.2 | results/window_search/20261010-131050 |
| `hasil_optimasi.csv` | Hasil optimasi PSO dan DE (model final) | §4.6 | results/models/*_search, lstm_* |
| `penyaringan_pso.csv` | Tuning tahap 1: penyaringan PSO | §4.6 | results/tuning/pso_penyaringan/20261010-202001 |
| `konfirmasi_pso.csv` | Tuning tahap 2: konfirmasi PSO | §4.6 | results/tuning/pso_konfirmasi |
| `penyaringan_de.csv` | Tuning tahap 1: penyaringan DE | §4.6 | results/tuning/de_penyaringan/20261010-191301 |
| `konfirmasi_de.csv` | Tuning tahap 2: konfirmasi DE | §4.6 | results/tuning/de_konfirmasi |
| `rmse_horizon_uji.csv` | RMSE per horizon pada data uji (USD) | §4.7.2 | predictions.npz model resmi |
| `perilaku_prediksi.csv` | Perilaku prediksi: validasi vs uji | §4.7.2 | predictions.npz model resmi |
| `metrik_uji.csv` | Hasil pada data uji | §4.7.1 | results/evaluation/20261011-132938 |
| `winrate.csv` | WinRate dan expected value | §4.8 | results/evaluation/20261011-132938 |
| `komposisi_sinyal.csv` | Komposisi sinyal (RR 1:1) | §4.8 | results/evaluation/20261011-132938 |
| `ablasi.csv` | Hasil ablasi fitur | §4.9 | results/ablation/20261010-134519 |
| `ablasi_perilaku_prediksi.csv` | Perilaku prediksi per kombinasi fitur (data uji) | §4.9 | results/ablation/20261010-134519 |
