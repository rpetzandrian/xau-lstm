# Semua tabel Bab IV

Angka berformat Indonesia. Dibuat ulang dengan `make laporan`.

## Ringkasan dataset

§4.2 · `ringkasan_dataset.csv` · sumber: data/raw/

| Data | Sumber | Frekuensi | Mulai | Akhir | Jumlah | Satuan |
| --- | --- | --- | --- | --- | --- | --- |
| Harga emas OHLCV | Yahoo Finance, GC=F | per jam (H1) | 2024-06-25 | 2026-09-28 | 12.940 | bar |
| Indeks dolar (proksi DXY) | FRED, DTWEXBGS | harian (hari kerja) | 2023-01-03 | 2026-09-18 | 930 | observasi |
| Federal Funds Rate | FRED, DFF | harian | 2023-01-01 | 2026-09-24 | 1.363 | observasi |
| CPI | FRED, CPIAUCSL | bulanan | 2023-01-01 | 2026-08-01 | 43 | observasi |
| Riwayat rilis CPI | ALFRED (vintage FRED) | per rilis | 2023-01-01 | 2026-09-11 | 1.195 | baris vintage (44 rilis dipakai) |

## Hasil penanganan missing value

§4.3.1 · `missing_value.csv` · sumber: data/raw/xauusd_raw.csv

| Keterangan | Jumlah |
| --- | --- |
| Bar awal | 12.940 |
| Slot jam yang seharusnya pasar buka | 13.554 |
| Slot hilang | 619 |
| Lubang (rangkaian slot hilang) | 36 |
| Lubang dibiarkan (libur / tutup lebih awal) | 26 |
| Lubang diisi forward fill | 10 |
| Bar diisi forward fill | 69 |
| Bar bertimestamp :30 digeser | 24 |
| Bar akhir | 13.009 |

## Daftar lubang yang diisi forward fill

§4.3.1 · `lubang_diisi.csv` · sumber: data/raw/xauusd_raw.csv

| Mulai (UTC) | Mulai (New York) | Hari | Bar |
| --- | --- | --- | --- |
| 2024-07-03 04:00 | 2024-07-03 00:00 | Rabu | 10 |
| 2024-12-24 05:00 | 2024-12-24 00:00 | Selasa | 10 |
| 2025-07-03 04:00 | 2025-07-03 00:00 | Kamis | 10 |
| 2025-07-13 22:00 | 2025-07-13 18:00 | Minggu | 6 |
| 2025-07-27 22:00 | 2025-07-27 18:00 | Minggu | 2 |
| 2025-09-15 23:00 | 2025-09-15 19:00 | Senin | 1 |
| 2025-10-06 22:00 | 2025-10-06 18:00 | Senin | 9 |
| 2025-12-24 05:00 | 2025-12-24 00:00 | Rabu | 10 |
| 2026-01-18 23:00 | 2026-01-18 18:00 | Minggu | 5 |
| 2026-04-20 03:00 | 2026-04-19 23:00 | Minggu | 6 |

## Pembagian data kronologis

§4.3.2 · `pembagian_data.csv` · sumber: data/processed/features.csv

| Bagian | Jumlah bar | Mulai | Akhir | Harga awal | Harga akhir | Perubahan (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Latih | 7.737 | 2024-07-02 | 2025-10-31 | 2.335,70 | 4.036,90 | 72,83 |
| Validasi | 2.579 | 2025-10-31 | 2026-04-17 | 4.032 | 4.809 | 19,27 |
| Uji | 2.579 | 2026-04-17 | 2026-09-28 | 4.822 | 4.187,50 | −13,16 |

## Proporsi nilai di luar [0, 1] setelah MinMax

§4.3.3 · `di_luar_rentang.csv` · sumber: data/processed/features.csv

| Fitur | Dipakai model | Di-clip | Validasi (%) | Uji (%) |
| --- | --- | --- | --- | --- |
| close | tidak | tidak | 65,84 | 51,18 |
| ema_10 | tidak | tidak | 68,59 | 56,11 |
| swing_high | tidak | tidak | 70,53 | 70,22 |
| swing_low | tidak | tidak | 74,53 | 63,24 |
| dxy | tidak | tidak | 29,86 | 45,17 |
| fed_funds | tidak | tidak | 99,92 | 100,00 |
| ret_1h | ya | tidak | 0,81 | 0,08 |
| hl_range | ya | tidak | 0,23 | 0 |
| ema_gap | ya | tidak | 1,05 | 0,16 |
| rsi_14 | ya | tidak | 0,27 | 0 |
| fib_prox_000 | ya | tidak | 0 | 0,04 |
| fib_prox_236 | ya | tidak | 0,04 | 0,04 |
| fib_prox_382 | ya | tidak | 0 | 0,04 |
| fib_prox_500 | ya | tidak | 0 | 0 |
| fib_prox_618 | ya | tidak | 0 | 0 |
| fib_prox_764 | ya | tidak | 0 | 0 |
| fib_prox_1000 | ya | tidak | 0 | 0,04 |
| dxy_ret_1d | ya | ya | 0 | 0 |
| ffr_change_30d | ya | ya | 0 | 5,70 |
| cpi_surprise | ya | ya | 4,42 | 61,34 |

## Korelasi antar fitur Fibonacci (rumus absolut, dipakai)

§4.4.2 · `korelasi_fibonacci.csv` · sumber: data/processed/features.csv

| Rasio | 0 | 0,236 | 0,382 | 0,5 | 0,618 | 0,764 | 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | 0,8763 | 0,4022 | −0,2963 | −0,7563 | −0,9538 | -1 |
| 0,236 | 0,8763 | 1 | 0,7458 | 0,091249 | −0,4633 | −0,7700 | −0,8763 |
| 0,382 | 0,4022 | 0,7458 | 1 | 0,7037 | 0,1872 | −0,2154 | −0,4022 |
| 0,5 | −0,2963 | 0,091249 | 0,7037 | 1 | 0,8111 | 0,4943 | 0,2963 |
| 0,618 | −0,7563 | −0,4633 | 0,1872 | 0,8111 | 1 | 0,8929 | 0,7563 |
| 0,764 | −0,9538 | −0,7700 | −0,2154 | 0,4943 | 0,8929 | 1 | 0,9538 |
| 1 | -1 | −0,8763 | −0,4022 | 0,2963 | 0,7563 | 0,9538 | 1 |

## Korelasi antar fitur Fibonacci (rumus bertanda)

§4.4.2 · `korelasi_fibonacci_bertanda.csv` · sumber: data/processed/features.csv

| Rasio | 0 | 0,236 | 0,382 | 0,5 | 0,618 | 0,764 | 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| 0,236 | 1 | 1 | 1,0000 | 1 | 1 | 1 | 1,0000 |
| 0,382 | 1 | 1,0000 | 1 | 1,0000 | 1,0000 | 1 | 1,0000 |
| 0,5 | 1 | 1 | 1,0000 | 1 | 1 | 1 | 1,0000 |
| 0,618 | 1 | 1 | 1,0000 | 1 | 1 | 1 | 1,0000 |
| 0,764 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| 1 | 1 | 1,0000 | 1,0000 | 1,0000 | 1,0000 | 1 | 1 |

## Dimensi data sekuensial

§4.4.4 · `dimensi_sekuensial.csv` · sumber: data/processed/dataset.npz

| Bagian | Jumlah bar | Stride | Sampel | Timestep | Fitur | Horizon |
| --- | --- | --- | --- | --- | --- | --- |
| Latih | 7.737 | 1 | 7.599 | 115 | 14 | 24 |
| Validasi | 2.579 | 1 | 2.441 | 115 | 14 | 24 |
| Uji | 2.579 | 24 | 102 | 115 | 14 | 24 |

## Konfigurasi dan hasil baseline

§4.5.1 · `baseline.csv` · sumber: results/models/baseline/20261010-132453

| Komponen | Nilai |
| --- | --- |
| Unit LSTM | 50 |
| Dropout | 0,2000 |
| Learning rate | 0,001000 |
| Epoch maksimal | 100 |
| Patience early stopping | 10 |
| Epoch berjalan | 44 |
| Epoch terbaik | 34 |
| RMSE return validasi | 0,015701 |
| Arah benar t+24 validasi (%) | 55,06 |
| Korelasi prediksi-aktual validasi | 0,1091 |
| Sebaran prediksi validasi | 0,001303 |
| Sebaran prediksi / sebaran aktual (%) | 8,27 |
| Prediksi t+24 positif validasi (%) | 80,29 |
| Return t+24 aktual positif validasi (%) | 56,29 |

## RMSE return baseline per horizon (validasi)

§4.5.1 · `rmse_horizon_validasi.csv` · sumber: results/models/baseline/20261010-132453

| Horizon | RMSE return (%) |
| --- | --- |
| 1 | 0,47 |
| 2 | 0,64 |
| 3 | 0,77 |
| 4 | 0,89 |
| 5 | 1,01 |
| 6 | 1,11 |
| 7 | 1,18 |
| 8 | 1,24 |
| 9 | 1,32 |
| 10 | 1,39 |
| 11 | 1,46 |
| 12 | 1,54 |
| 13 | 1,59 |
| 14 | 1,65 |
| 15 | 1,71 |
| 16 | 1,76 |
| 17 | 1,82 |
| 18 | 1,88 |
| 19 | 1,94 |
| 20 | 1,99 |
| 21 | 2,05 |
| 22 | 2,10 |
| 23 | 2,14 |
| 24 | 2,19 |

## Hasil pencarian panjang window input

§4.5.2 · `window.csv` · sumber: results/window_search/20261010-131050

| Window (bar) | Hari trading | Epoch berjalan | Epoch terbaik | RMSE return validasi | Arah t+24 validasi (%) | MAE uji | RMSE uji | MAPE uji (%) | R2 uji | Arah t+24 uji (%) | WinRate RR 1:1 (%) | EV RR 1:1 (R) | WinRate RR 1:2 (%) | EV RR 1:2 (R) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 23 | 1 | 44 | 34 | 0,015924 | 53,53 | 35,91 | 41,88 | 0,83 | 0,9474 | 49,48 | 45,36 | −0,093 | 27,84 | −0,165 |
| 46 | 2 | 44 | 34 | 0,015924 | 53,57 | 35,91 | 41,88 | 0,83 | 0,9474 | 49,48 | 45,36 | −0,093 | 27,84 | −0,165 |
| 69 | 3 | 44 | 34 | 0,015924 | 53,57 | 35,91 | 41,88 | 0,83 | 0,9474 | 49,48 | 45,36 | −0,093 | 27,84 | −0,165 |
| 115 | 5 | 44 | 34 | 0,015924 | 53,57 | 35,91 | 41,88 | 0,83 | 0,9474 | 49,48 | 45,36 | −0,093 | 27,84 | −0,165 |
| 230 | 10 | 44 | 34 | 0,015924 | 53,57 | 35,91 | 41,88 | 0,83 | 0,9474 | 49,48 | 45,36 | −0,093 | 27,84 | −0,165 |

## Hasil optimasi PSO dan DE (model final)

§4.6 · `hasil_optimasi.csv` · sumber: results/models/*_search, lstm_*

| Algoritma | w | c1 | c2 | Vmax | Unit | Dropout | Learning rate | Skor pencarian | Iterasi terbaik | Epoch berjalan | Epoch terbaik | RMSE return validasi final | F | CR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PSO | 0,9000 | 1 | 2 | 0,2000 | 75 | 0,076757 | 0,005714 | 0,015484 | 3 | 35 | 25 | 0,015372 | – | – |
| DE | – | – | – | – | 18 | 0,030238 | 0,004305 | 0,015584 | 5 | 36 | 26 | 0,015346 | 0,8000 | 0,7000 |

## Tuning tahap 1: penyaringan PSO

§4.6 · `penyaringan_pso.csv` · sumber: results/tuning/pso_penyaringan/20261010-202001

| Peringkat | Kombinasi | w | c1 | c2 | Unit | Dropout | Learning rate | Iterasi terbaik | Kandidat unik dilatih | Skor penyaringan |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 12 | 0,9000 | 1 | 2 | 104 | 0,2722 | 0,006012 | 5 | 36 | 0,015750 |
| 2 | 10 | 0,9000 | 2 | 2 | 104 | 0,2644 | 0,003934 | 5 | 36 | 0,015750 |
| 3 | 5 | 0,7000 | 1,50 | 1,50 | 128 | 0,2801 | 0,002893 | 5 | 36 | 0,015768 |
| 4 | 7 | 0,7000 | 2 | 1 | 128 | 0,1490 | 0,003243 | 5 | 36 | 0,015778 |
| 5 | 9 | 0,9000 | 1,50 | 1,50 | 126 | 0,1792 | 0,004369 | 5 | 36 | 0,015778 |
| 6 | 6 | 0,7000 | 2 | 2 | 128 | 0,1960 | 0,003565 | 5 | 36 | 0,015779 |
| 7 | 8 | 0,7000 | 1 | 2 | 126 | 0,1817 | 0,002613 | 5 | 36 | 0,015780 |
| 8 | 11 | 0,9000 | 2 | 1 | 107 | 0,1275 | 0,006937 | 4 | 36 | 0,015785 |
| 9 | 2 | 0,4000 | 2 | 2 | 100 | 0,066558 | 0,002220 | 5 | 36 | 0,015807 |
| 10 | 1 | 0,4000 | 1,50 | 1,50 | 123 | 0,1778 | 0,001274 | 5 | 36 | 0,015837 |
| 11 | 4 | 0,4000 | 1 | 2 | 122 | 0,1268 | 0,000765 | 4 | 36 | 0,015852 |
| 12 | 3 | 0,4000 | 2 | 1 | 122 | 0,1559 | 0,000703 | 0 | 36 | 0,015875 |

## Tuning tahap 2: konfirmasi PSO

§4.6 · `konfirmasi_pso.csv` · sumber: results/tuning/pso_konfirmasi

| Peringkat penyaringan | Kombinasi | w | c1 | c2 | Unit | Dropout | Learning rate | Iterasi terbaik | Kandidat unik dilatih | Skor penyaringan | Skor pencarian penuh | RMSE return validasi final | Arah t+24 validasi (%) | MAE uji | RMSE uji | Arah t+24 uji (%) | WinRate RR 1:1 (%) | EV RR 1:1 (R) | WinRate RR 1:2 (%) | EV RR 1:2 (R) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 12 | 0,9000 | 1 | 2 | 75 | 0,076757 | 0,005714 | 3 | 110 | 0,015750 | 0,015484 | 0,015372 | 57,07 | 36,70 | 43,23 | 46,08 | 51,96 | 0,039 | 36,27 | 0,088 |
| 2 | 10 | 0,9000 | 2 | 2 | 75 | 0,076757 | 0,005714 | 3 | 110 | 0,015750 | 0,015484 | 0,015372 | 57,07 | 36,70 | 43,23 | 46,08 | 51,96 | 0,039 | 36,27 | 0,088 |
| 3 | 5 | 0,7000 | 1,50 | 1,50 | 59 | 0,1030 | 0,006106 | 4 | 110 | 0,015768 | 0,015487 | 0,015471 | 55,43 | 36,25 | 42,74 | 45,10 | 53,92 | 0,078 | 37,25 | 0,118 |
| 4 | 7 | 0,7000 | 2 | 1 | 59 | 0,1499 | 0,005606 | 3 | 110 | 0,015778 | 0,015522 | 0,015476 | 56,42 | 37,27 | 43,93 | 46,08 | 53,92 | 0,078 | 37,25 | 0,118 |

## Tuning tahap 1: penyaringan DE

§4.6 · `penyaringan_de.csv` · sumber: results/tuning/de_penyaringan/20261010-191301

| Peringkat | Kombinasi | F | CR | Unit | Dropout | Learning rate | Iterasi terbaik | Kandidat unik dilatih | Skor penyaringan |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 8 | 1 | 0,7000 | 122 | 0,5000 | 0,004231 | 4 | 36 | 0,015741 |
| 2 | 5 | 0,8000 | 0,7000 | 122 | 0,5000 | 0,004880 | 4 | 36 | 0,015743 |
| 3 | 2 | 0,5000 | 0,7000 | 122 | 0,3382 | 0,002978 | 4 | 36 | 0,015745 |
| 4 | 9 | 1 | 0,9000 | 128 | 0,4145 | 0,004358 | 5 | 32 | 0,015748 |
| 5 | 7 | 1 | 0,3000 | 122 | 0,1734 | 0,002109 | 2 | 35 | 0,015767 |
| 6 | 4 | 0,8000 | 0,3000 | 128 | 0,2820 | 0,003843 | 5 | 35 | 0,015772 |
| 7 | 6 | 0,8000 | 0,9000 | 84 | 0,5000 | 0,003460 | 5 | 34 | 0,015781 |
| 8 | 1 | 0,5000 | 0,3000 | 122 | 0,1282 | 0,001670 | 4 | 35 | 0,015782 |
| 9 | 3 | 0,5000 | 0,9000 | 119 | 0,1947 | 0,002189 | 5 | 34 | 0,015805 |

## Tuning tahap 2: konfirmasi DE

§4.6 · `konfirmasi_de.csv` · sumber: results/tuning/de_konfirmasi

| Peringkat penyaringan | Kombinasi | F | CR | Unit | Dropout | Learning rate | Iterasi terbaik | Kandidat unik dilatih | Skor penyaringan | Skor pencarian penuh | RMSE return validasi final | Arah t+24 validasi (%) | MAE uji | RMSE uji | Arah t+24 uji (%) | WinRate RR 1:1 (%) | EV RR 1:1 (R) | WinRate RR 1:2 (%) | EV RR 1:2 (R) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 8 | 1 | 0,7000 | 49 | 0 | 0,008963 | 8 | 107 | 0,015741 | 0,015571 | 0,015356 | 54,65 | 37,42 | 43,93 | 41,18 | 43,14 | −0,137 | 29,41 | −0,118 |
| 2 | 5 | 0,8000 | 0,7000 | 18 | 0,030238 | 0,004305 | 5 | 109 | 0,015743 | 0,015584 | 0,015346 | 57,20 | 36,61 | 43,10 | 44,12 | 49,02 | −0,020 | 34,31 | 0,029 |
| 3 | 2 | 0,5000 | 0,7000 | 75 | 0,057123 | 0,004826 | 10 | 109 | 0,015745 | 0,015528 | 0,015378 | 57,73 | 36,76 | 43,34 | 47,06 | 50,98 | 0,020 | 36,27 | 0,088 |
| 4 | 9 | 1 | 0,9000 | 117 | 0,2583 | 0,003541 | 7 | 106 | 0,015748 | 0,015664 | 0,015433 | 56,38 | 36,93 | 43,46 | 42,16 | 49,02 | −0,020 | 33,33 | −0,000 |

## RMSE per horizon pada data uji (USD)

§4.7.2 · `rmse_horizon_uji.csv` · sumber: predictions.npz model resmi

| Horizon | Baseline | LSTM-PSO | LSTM-DE |
| --- | --- | --- | --- |
| 1 | 14,22 | 14,12 | 13,78 |
| 2 | 20,38 | 21,92 | 21,56 |
| 3 | 25,31 | 26,79 | 26,27 |
| 4 | 29,26 | 29,99 | 29,42 |
| 5 | 32,59 | 33,26 | 32,45 |
| 6 | 34,09 | 32,97 | 33,78 |
| 7 | 35,23 | 35,20 | 35,39 |
| 8 | 38,03 | 38,34 | 38,14 |
| 9 | 38,87 | 39,43 | 39,55 |
| 10 | 40,12 | 41,31 | 40,94 |
| 11 | 41,50 | 41,89 | 42,16 |
| 12 | 43,71 | 44,65 | 44,66 |
| 13 | 44,02 | 45,99 | 45,59 |
| 14 | 49,36 | 50,79 | 50,53 |
| 15 | 51,61 | 53,92 | 52,86 |
| 16 | 54,50 | 55,90 | 56,06 |
| 17 | 54,66 | 55,95 | 55,99 |
| 18 | 57,39 | 60,28 | 59,81 |
| 19 | 59,95 | 62,12 | 61,95 |
| 20 | 63,53 | 65,64 | 65,16 |
| 21 | 65,40 | 67,11 | 67,13 |
| 22 | 67,17 | 69,41 | 68,49 |
| 23 | 65,75 | 68,56 | 67,95 |
| 24 | 66,95 | 69,33 | 69,06 |

## Perilaku prediksi: validasi vs uji

§4.7.2 · `perilaku_prediksi.csv` · sumber: predictions.npz model resmi

| Ukuran | Baseline | LSTM-PSO | LSTM-DE |
| --- | --- | --- | --- |
| Sebaran prediksi validasi | 0,001303 | 0,003298 | 0,002869 |
| Sebaran prediksi uji | 0,001361 | 0,002237 | 0,002187 |
| Korelasi validasi | 0,1091 | 0,2254 | 0,2378 |
| Korelasi uji | −0,017005 | −0,074350 | −0,065772 |
| Menebak naik t+24 uji (%) | 78,43 | 88,24 | 88,24 |
| Benar saat harga naik uji (%) | 74,47 | 87,23 | 85,11 |
| Benar saat harga turun uji (%) | 18,18 | 10,91 | 9,09 |
| Return t+24 aktual naik uji (%) | 46,08 | 46,08 | 46,08 |

## Hasil pada data uji

§4.7.1 · `metrik_uji.csv` · sumber: results/evaluation/20261011-132938

| Model | MAE | RMSE | MAPE (%) | R2 | Arah t+24 (%) | Arah semua jam (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 35,36 | 41,66 | 0,81 | 0,9527 | 44,12 | 47,67 |
| LSTM-PSO | 36,70 | 43,23 | 0,84 | 0,9498 | 46,08 | 47,99 |
| LSTM-DE | 36,61 | 43,10 | 0,84 | 0,9503 | 44,12 | 47,46 |

## WinRate dan expected value

§4.8 · `winrate.csv` · sumber: results/evaluation/20261011-132938

| Model | RR | Sinyal | Menang | Kalah | Ambigu | WinRate (%) | Titik impas (%) | Selisih (poin) | Expected value (R) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 1:1 | 102 | 48 | 54 | 12 | 47,06 | 50,00 | −2,94 | −0,059 |
| Baseline | 1:2 | 102 | 31 | 71 | 9 | 30,39 | 33,33 | −2,94 | −0,088 |
| LSTM-PSO | 1:1 | 102 | 53 | 49 | 11 | 51,96 | 50,00 | 1,96 | 0,039 |
| LSTM-PSO | 1:2 | 102 | 37 | 65 | 8 | 36,27 | 33,33 | 2,94 | 0,088 |
| LSTM-DE | 1:1 | 102 | 50 | 52 | 11 | 49,02 | 50,00 | −0,98 | −0,020 |
| LSTM-DE | 1:2 | 102 | 35 | 67 | 8 | 34,31 | 33,33 | 0,98 | 0,029 |

## Komposisi sinyal (RR 1:1)

§4.8 · `komposisi_sinyal.csv` · sumber: results/evaluation/20261011-132938

| Model | Buy | WinRate buy (%) | Sell | WinRate sell (%) | Trade ambigu | Median jarak SL (USD) |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 80 | 51,25 | 22 | 31,82 | 12 | 16,23 |
| LSTM-PSO | 90 | 54,44 | 12 | 33,33 | 11 | 17,67 |
| LSTM-DE | 90 | 53,33 | 12 | 16,67 | 11 | 17,67 |

## Hasil ablasi fitur

§4.9 · `ablasi.csv` · sumber: results/ablation/20261010-134519

| Kode | Jumlah fitur | RMSE return validasi | Selisih vs naif validasi (%) | Arah t+24 validasi (%) | MAE uji | RMSE uji | Arah t+24 uji (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 4 | 0,015752 | −0,30 | 56,50 | 34,93 | 41,20 | 46,08 |
| A1 | 11 | 0,015583 | −1,37 | 57,85 | 35,81 | 42,16 | 47,06 |
| A2 | 7 | 0,015747 | −0,34 | 55,56 | 34,90 | 41,18 | 45,10 |
| A3 | 14 | 0,015701 | −0,63 | 55,06 | 35,36 | 41,66 | 44,12 |

## Perilaku prediksi per kombinasi fitur (data uji)

§4.9 · `ablasi_perilaku_prediksi.csv` · sumber: results/ablation/20261010-134519

| Kode | Sebaran prediksi uji | Menebak naik t+24 (%) | Benar saat harga turun (%) |
| --- | --- | --- | --- |
| A0 | 0,000879 | 100,00 | 0 |
| A1 | 0,002039 | 83,33 | 16,36 |
| A2 | 0,000891 | 99,02 | 0 |
| A3 | 0,001361 | 78,43 | 18,18 |
