"""Orkestrator pipeline: tiap --stage hanya memanggil fungsi di src/.

Contoh: uv run python main.py --stage train_baseline (atau make baseline).
"""

from __future__ import annotations

import argparse

import pandas as pd

import config

STAGES = (
    "fetch_data",
    "build_features",
    "train_baseline",
    "optimize_pso",
    "optimize_de",
    "screen_pso",
    "screen_de",
    "confirm_pso",
    "confirm_de",
    "evaluate",
    "segment",
    "ablation",
    "horizon",
    "window_search",
    "window_diagnostic",
    "figures",
    "tables",
)


def stage_fetch_data() -> None:
    """Bab 3.2 — perbarui data harga lalu data makro di `data/raw/`."""
    fetch_price()
    fetch_macro()


def fetch_price() -> None:
    """Tambah bar OHLCV baru ke data/raw (riwayat lama tidak pernah ditimpa)."""
    from src.data_collection import update_price_data

    # Unduh bar baru sejak bar terakhir yang tersimpan, lalu gabungkan ke file mentah.
    _, stats = update_price_data(
        path=config.PRICE_RAW_CSV,
        ticker=config.TICKER,
        start=config.START_DATE,
        interval=config.INTERVAL,
        end=config.END_DATE,
    )

    print(
        f"    {stats['sebelum']} -> {stats['sesudah']} bar "
        f"(+{stats['ditambahkan']}) | {stats['mulai']} .. {stats['sampai']}"
    )


def fetch_macro() -> None:
    """Unduh ulang seri FRED dan riwayat rilis CPI (dilewati bila FRED_API_KEY kosong)."""
    from src.data_collection import (
        fetch_macro_series,
        fetch_release_history,
        make_client,
        save_macro_data,
        save_release_history,
    )

    # Tanpa API key, data makro lama tetap dipakai.
    if not config.FRED_API_KEY:
        print("    FRED_API_KEY kosong di .env — data makro dilewati.")
        return

    client = make_client(config.FRED_API_KEY)

    # Unduh indeks dolar, FFR, dan CPI, lalu simpan apa adanya.
    df = fetch_macro_series(config.FRED_SERIES, config.MACRO_START_DATE, client)
    save_macro_data(df, config.MACRO_RAW_CSV)

    print(f"    {len(df)} tanggal -> {config.MACRO_RAW_CSV.relative_to(config.ROOT_DIR)}")

    # Unduh riwayat rilis CPI untuk mengetahui tanggal dan nilai rilis pertamanya.
    vintages = fetch_release_history(config.CPI_SERIES_ID, config.MACRO_START_DATE, client)
    save_release_history(vintages, config.CPI_VINTAGES_CSV)
    print(
        f"    {len(vintages)} baris vintage {config.CPI_SERIES_ID} -> "
        f"{config.CPI_VINTAGES_CSV.relative_to(config.ROOT_DIR)}"
    )


def stage_build_features() -> None:
    """Bab 3.3–3.4 — cleaning -> fitur -> split -> scaling -> sliding window.

    Missing value dibereskan dulu; fitur dihitung sebelum split.
    """
    df = clean_price()
    features = build_features(df)
    build_dataset(features)


def clean_price() -> pd.DataFrame:
    """Forward fill bar yang hilang di jam pasar buka -> `config.PRICE_CLEAN_CSV`."""
    from src.data_collection import load_price_data
    from src.preprocessing import clean_price_data, list_filled_gaps

    # Baca harga mentah, lalu bersihkan sesuai jadwal pasar COMEX.
    raw = load_price_data(config.PRICE_RAW_CSV)
    df, stats = clean_price_data(
        raw,
        freq=config.INTERVAL,
        market_tz=config.MARKET_TZ,
        daily_close_hour=config.MARKET_DAILY_CLOSE_HOUR,
        daily_reopen_hour=config.MARKET_DAILY_REOPEN_HOUR,
        max_gap_bars=config.MAX_FFILL_BARS,
    )

    # Simpan harga bersih.
    config.PRICE_CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.PRICE_CLEAN_CSV)

    # Tampilkan ringkasan pembersihan dan daftar lubang yang diisi.
    print(
        f"    {stats['bar_awal']} -> {stats['bar_akhir']} bar | "
        f"{stats['bar_digeser']} bar :30 digeser ke grid | "
        f"{stats['bar_diisi']} bar diisi dari {stats['lubang_diisi']} lubang"
    )
    print(
        f"    dibiarkan (pasar tutup): {stats['lubang_early_close']} lubang early close, "
        f"{stats['lubang_libur_panjang']} lubang > {config.MAX_FFILL_BARS} bar"
    )
    for row in list_filled_gaps(df).itertuples(index=False):
        start_et = row.mulai.tz_convert(config.MARKET_TZ).strftime("%a %Y-%m-%d %H:%M ET")
        print(f"      diisi: {row.mulai} ({start_et})  {row.bar} bar")
    print(f"    -> {config.PRICE_CLEAN_CSV.relative_to(config.ROOT_DIR)}")
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Bab 3.4 — EMA/RSI, fitur relatif, Fibonacci, dan makro; warm-up awal dibuang."""
    from src.data_collection import load_macro_data, load_release_history
    from src.features import (
        add_fib_proximity_features,
        align_macro_to_price,
        compute_ema,
        compute_macro_surprise,
        compute_relative_price_features,
        compute_rsi,
        daily_level_change,
        daily_pct_change,
        first_release_changes,
        naive_forecast,
    )

    # Data makro harus sudah diunduh.
    for path in (config.MACRO_RAW_CSV, config.CPI_VINTAGES_CSV):
        if not path.exists():
            raise FileNotFoundError(f"{path} belum ada — jalankan dulu --stage fetch_data.")

    # Indikator teknikal (EMA, RSI) dan fitur harga relatif.
    out = df.copy()
    ema = compute_ema(out["close"], config.EMA_PERIOD)
    rsi = compute_rsi(out["close"], config.RSI_PERIOD)
    out[ema.name] = ema
    out[rsi.name] = rsi
    out = out.join(compute_relative_price_features(out, ema))
    # Fitur Fibonacci dari swing 115 bar terakhir.
    out = add_fib_proximity_features(out, config.FIB_WINDOW_HOURS, config.FIB_RATIOS)

    # Level DXY/FFR tetap disimpan sebagai referensi; yang masuk model versi perubahannya.
    levels = load_macro_data(config.MACRO_RAW_CSV)[["dxy", "fed_funds"]]
    daily = levels.assign(
        dxy_ret_1d=daily_pct_change(levels["dxy"]),
        ffr_change_30d=daily_level_change(levels["fed_funds"], config.FFR_CHANGE_DAYS),
    )
    # CPI surprise = perubahan CPI aktual dikurangi rata-rata tiga rilis sebelumnya.
    cpi = first_release_changes(
        load_release_history(config.CPI_VINTAGES_CSV), config.MACRO_START_DATE
    )
    forecast = naive_forecast(cpi["mom"], config.CPI_SURPRISE_WINDOW)
    cpi_surprise = compute_macro_surprise(cpi["mom"], forecast).rename("cpi_surprise")
    # Pasangkan nilai makro ke tiap bar sesuai waktu tersedianya.
    macro = align_macro_to_price(
        out.index,
        daily,
        cpi_surprise.to_frame(),
        freq=config.INTERVAL,
        market_tz=config.MARKET_TZ,
        daily_lag_days=config.MACRO_DAILY_LAG_DAYS,
        release_time=config.CPI_RELEASE_TIME_ET,
    )
    out = out.join(macro)

    # Buang warm-up di awal saja; NaN di tengah deret = bug, harus kelihatan.
    complete = out.notna().all(axis=1)
    first_ok = complete.idxmax()
    warmup = int(out.index.get_loc(first_ok))
    out = out.loc[first_ok:]
    holes = int((~out.notna().all(axis=1)).sum())
    if holes:
        raise ValueError(f"{holes} baris masih punya NaN setelah warm-up — cek penyelarasan.")

    # Simpan semua fitur, lalu tampilkan ringkasannya.
    config.FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.FEATURES_CSV)

    print(
        f"    fitur: {len(df)} bar -> {len(out)} bar ({warmup} bar warm-up dibuang) | "
        f"{out.index[0]} .. {out.index[-1]}"
    )
    print(f"    kolom: {', '.join(out.columns)}")
    print(
        f"    CPI: {len(cpi)} rilis, surprise terakhir {cpi_surprise.iloc[-1]:+.3f} pp "
        f"(rilis {cpi_surprise.index[-1].date()})"
    )
    print(f"    -> {config.FEATURES_CSV.relative_to(config.ROOT_DIR)}")
    return out


def build_dataset(
    features: pd.DataFrame,
    feature_columns: list[str] | None = None,
    path=None,
    seq_len: int | None = None,
    first_anchor: int | None = None,
) -> None:
    """Split kronologis -> MinMax (fit di latih) + clip makro -> sliding window -> .npz."""
    import numpy as np

    from src.features import build_sequences
    from src.preprocessing import (
        apply_scaler,
        clip_to_range,
        fit_scaler,
        out_of_range_share,
        scaler_params,
        time_series_split,
    )

    # Pakai setelan config.py kecuali diganti oleh ablasi atau pencarian window.
    columns = list(config.FEATURE_COLUMNS if feature_columns is None else feature_columns)
    clip_columns = [c for c in config.CLIP_COLUMNS if c in columns]
    path = config.DATASET_NPZ if path is None else path
    seq_len = config.SEQUENCE_LENGTH if seq_len is None else seq_len

    # Bagi data 60/20/20 berurutan waktu.
    splits = dict(
        zip(
            ("train", "val", "test"),
            time_series_split(features, config.TRAIN_RATIO, config.VAL_RATIO, config.TEST_RATIO),
            strict=True,
        )
    )
    # Min dan max dihitung dari data latih saja.
    scaler = fit_scaler(splits["train"], columns, config.FEATURE_RANGE)

    # Latih & validasi: jendela digeser 1 jam. Uji: digeser 24 jam supaya tidak tumpang tindih.
    strides = {
        "train": config.TRAIN_STRIDE_HOURS,
        "val": config.TRAIN_STRIDE_HOURS,
        "test": config.EVAL_STRIDE_HOURS,
    }
    # Nama fitur dan parameter scaler ikut disimpan bersama dataset.
    arrays: dict[str, np.ndarray] = {
        "feature_columns": np.asarray(columns),
        "clip_columns": np.asarray(clip_columns, dtype=str),
    }
    arrays.update(scaler_params(scaler))

    for name, part in splits.items():
        # Normalisasi dengan min/max data latih.
        scaled = apply_scaler(scaler, part)
        # Diagnosis dihitung SEBELUM clip, supaya terlihat seberapa jauh val/test melenceng.
        outside = out_of_range_share(scaled, columns)
        # Batasi fitur makro ke [0, 1], lalu bentuk jendela input dan targetnya.
        scaled = clip_to_range(scaled, clip_columns, config.FEATURE_RANGE)
        seq = build_sequences(
            scaled,
            columns,
            close=part[config.TARGET_COLUMN],
            seq_len=seq_len,
            horizon=config.FORECAST_HORIZON,
            stride=strides[name],
            first_anchor=first_anchor,
        )
        arrays.update({f"{key}_{name}": value for key, value in seq.items()})

        # Tampilkan ukuran data dan fitur yang keluar dari rentang data latih.
        print(
            f"    {name:<5} {len(part):>5} bar | {part.index[0].date()} .. {part.index[-1].date()}"
            f" | stride {strides[name]:>2} -> X {seq['X'].shape}, y {seq['y'].shape}"
        )
        if name != "train":
            outside = outside[outside > 0].sort_values(ascending=False)
            if not outside.empty:
                detail = ", ".join(
                    f"{col} {share:.0%}{' (di-clip)' if col in clip_columns else ''}"
                    for col, share in outside.items()
                )
                print(f"          di luar [0,1] sebelum clip: {detail}")

    # Simpan semuanya ke satu file .npz.
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    print(f"    -> {path.relative_to(config.ROOT_DIR)}")


def stage_train_baseline() -> None:
    """Bab 3.5 — latih LSTM baseline; tiap run disimpan di folder baru."""
    train_and_evaluate("baseline", config.BASELINE_CONFIG)


def train_and_evaluate(run_name: str, hyperparams: dict, dataset_path=None) -> dict:
    """Latih satu model, evaluasi di data uji, dan simpan artefaknya.

    Dipakai baseline, model final PSO/DE, ablasi, pencarian window, dan eksperimen horizon.
    """
    import hashlib

    import numpy as np

    from src.evaluation.metrics import (
        evaluate_rolling_windows,
        naive_baseline_predict,
        return_rmse,
    )
    from src.features import returns_to_price
    from src.models.lstm_model import build_lstm_model, compute_device, set_seed, train_model
    from src.utils.run_store import append_run_log, new_run_dir, save_json

    # Muat dataset; hash-nya dicatat supaya ketahuan model dilatih dari data yang mana.
    dataset_path = config.DATASET_NPZ if dataset_path is None else dataset_path
    if not dataset_path.exists():
        raise FileNotFoundError(f"{dataset_path} belum ada — jalankan --stage build_features.")
    data = np.load(dataset_path)
    dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()[:12]

    # Tetapkan seed dan siapkan folder run baru.
    set_seed(config.RANDOM_SEED)
    run_dir = new_run_dir(config.RUNS_DIR, run_name)
    print(f"    run: {run_dir.relative_to(config.ROOT_DIR)} | {hyperparams}")

    # Bangun model, lalu latih dengan early stopping.
    model = build_lstm_model(
        input_shape=data["X_train"].shape[1:],
        output_length=data["y_train"].shape[1],
        **hyperparams,
    )
    history = train_model(
        model,
        data["X_train"],
        data["y_train"],
        data["X_val"],
        data["y_val"],
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        patience=config.EARLY_STOPPING_PATIENCE,
    )

    # Prediksi data validasi dan uji, lalu ubah return menjadi harga USD.
    y_pred_val = model.predict(data["X_val"], verbose=0)
    y_pred_test = model.predict(data["X_test"], verbose=0)
    anchors = data["anchor_prices_test"]
    actual = returns_to_price(anchors, data["y_test"])
    predicted = returns_to_price(anchors, y_pred_test)
    naive = returns_to_price(anchors, naive_baseline_predict(*data["y_test"].shape))

    # Hitung metrik model dan model naif sebagai pembanding.
    test_model, per_window = evaluate_rolling_windows(actual, predicted)
    test_naive, _ = evaluate_rolling_windows(actual, naive)
    val_losses = history.history["val_loss"]
    metrics = {
        "val_return_rmse": return_rmse(data["y_val"], y_pred_val),
        "val_return_rmse_naive": return_rmse(data["y_val"], np.zeros_like(data["y_val"])),
        "test": test_model,
        "test_naive": test_naive,
        "epochs_run": len(val_losses),
        "best_epoch": int(np.argmin(val_losses)) + 1,
    }

    # Simpan model, riwayat loss, metrik per jendela, dan prediksinya.
    model.save(run_dir / "model.keras")
    pd.DataFrame(history.history).rename_axis("epoch").to_csv(run_dir / "history.csv")
    per_window.assign(anchor_time=data["anchor_times_test"]).to_csv(
        run_dir / "test_per_window.csv", index=False
    )
    np.savez_compressed(
        run_dir / "predictions.npz",
        y_pred_val=y_pred_val,
        y_pred_test=y_pred_test,
        predicted_prices_test=predicted,
        actual_prices_test=actual,
        anchor_times_test=data["anchor_times_test"],
        target_times_test=data["target_times_test"],
    )
    save_json(metrics, run_dir / "metrics.json")
    # Catat semua setelan run supaya bisa diulang.
    save_json(
        {
            "run_name": run_name,
            "hyperparams": hyperparams,
            "feature_columns": [str(c) for c in data["feature_columns"]],
            "clip_columns": [str(c) for c in data["clip_columns"]]
            if "clip_columns" in data.files
            else [],
            "sequence_length": int(data["X_train"].shape[1]),
            "forecast_horizon": int(data["y_train"].shape[1]),
            "epochs": config.EPOCHS,
            "batch_size": config.BATCH_SIZE,
            "early_stopping_patience": config.EARLY_STOPPING_PATIENCE,
            "random_seed": config.RANDOM_SEED,
            "dataset_sha256": dataset_hash,
            "device": compute_device(),
        },
        run_dir / "config.json",
    )
    # Tambahkan ringkasan run ini ke runs.csv.
    append_run_log(
        {
            "run_dir": str(run_dir.relative_to(config.ROOT_DIR)),
            "run_name": run_name,
            **hyperparams,
            "n_features": len(data["feature_columns"]),
            "seed": config.RANDOM_SEED,
            "dataset_sha256": dataset_hash,
            "epochs_run": metrics["epochs_run"],
            "best_epoch": metrics["best_epoch"],
            "val_return_rmse": metrics["val_return_rmse"],
            **{f"test_{k}": v for k, v in test_model.items() if k != "n_windows"},
            **{f"naive_{k}": v for k, v in test_naive.items() if k != "n_windows"},
        },
        config.RUNS_LOG,
    )

    # Tampilkan hasil di terminal.
    print(
        f"    epoch {metrics['best_epoch']}/{metrics['epochs_run']} terbaik | "
        f"val return RMSE {metrics['val_return_rmse']:.5f} "
        f"(naif {metrics['val_return_rmse_naive']:.5f})"
    )
    print(f"    test ({test_model['n_windows']} jendela {data['y_test'].shape[1]} jam):")
    for label, m in (("model", test_model), ("naif ", test_naive)):
        print(
            f"      {label}  MAE {m['MAE']:8.2f} | RMSE {m['RMSE']:8.2f} | "
            f"MAPE {m['MAPE']:5.3f}% | R2 {m['R2']:.4f}"
        )
    print(f"    -> {run_dir.relative_to(config.ROOT_DIR)} (+ ringkasan di {config.RUNS_LOG.name})")
    return {**metrics, "run_dir": run_dir}


def stage_optimize_pso() -> None:
    """Bab 3.6.1 — cari hyperparameter terbaik dengan PSO, lalu latih LSTM-PSO final."""
    from src.optimization import PSOOptimizer

    # Parameter PSO diambil dari hasil tuning di config.py.
    run_optimization(
        PSOOptimizer,
        inertia=config.PSO_INERTIA,
        cognitive=config.PSO_COGNITIVE,
        social=config.PSO_SOCIAL,
        max_velocity=config.PSO_MAX_VELOCITY,
    )


def stage_optimize_de() -> None:
    """Bab 3.6.2 — cari hyperparameter terbaik dengan DE, lalu latih LSTM-DE final."""
    from src.optimization import DEOptimizer

    # Parameter DE diambil dari hasil tuning di config.py.
    run_optimization(DEOptimizer, mutation=config.DE_MUTATION, crossover=config.DE_CROSSOVER)


def run_optimization(
    optimizer_cls,
    run_name: str | None = None,
    population_size: int | None = None,
    max_iter: int | None = None,
    train_stride: int = 1,
    train_final: bool = True,
    **algorithm_params,
) -> dict:
    """Jalankan PSO/DE dengan objektif & anggaran sama, lalu latih model final.

    Skor = RMSE return validasi (pooled, tanpa konversi harga); data uji tidak disentuh.
    Skor kandidat diambil dari cache bila hyperparameter yang sama pernah dilatih.
    Anggaran lebih kecil & train_stride > 1 hanya dipakai tahap penyaringan tuning.
    """
    import hashlib

    import numpy as np

    from src.models.lstm_model import compute_device
    from src.optimization.objective import cached_objective, make_lstm_objective
    from src.utils.run_store import new_run_dir, save_json

    # Muat dataset dan tentukan anggaran pencarian.
    if not config.DATASET_NPZ.exists():
        raise FileNotFoundError(
            f"{config.DATASET_NPZ} belum ada — jalankan --stage build_features."
        )
    data = np.load(config.DATASET_NPZ)
    dataset_hash = hashlib.sha256(config.DATASET_NPZ.read_bytes()).hexdigest()[:12]
    population_size = population_size or config.OPT_POPULATION_SIZE
    max_iter = max_iter or config.OPT_MAX_ITER
    # Angka GPU berbeda tipis dari CPU, jadi skor GPU disimpan terpisah (mis. _TeslaT4).
    device = compute_device()
    tag = (
        f"{dataset_hash}_e{config.OPT_EPOCHS}"
        f"p{config.OPT_EARLY_STOPPING_PATIENCE}s{config.RANDOM_SEED}"
        + (f"_st{train_stride}" if train_stride > 1 else "")
        + ("" if device == "CPU" else "_" + "".join(c for c in device if c.isalnum()))
    )

    # Siapkan fungsi fitness (RMSE return validasi), dibungkus cache skor.
    objective = make_lstm_objective(
        data["X_train"][::train_stride],
        data["y_train"][::train_stride],
        data["X_val"],
        data["y_val"],
        epochs=config.OPT_EPOCHS,
        batch_size=config.BATCH_SIZE,
        patience=config.OPT_EARLY_STOPPING_PATIENCE,
        seed=config.RANDOM_SEED,
    )
    objective, cache_stats = cached_objective(
        objective, config.OPT_CACHE_DIR, optimizer_cls.name, tag
    )
    # Siapkan optimizer dengan ruang pencarian yang sama untuk PSO dan DE.
    optimizer = optimizer_cls(
        objective,
        config.HYPERPARAM_BOUNDS,
        population_size=population_size,
        max_iter=max_iter,
        seed=config.RANDOM_SEED,
        int_params=config.INT_HYPERPARAMS,
        log_params=config.LOG_HYPERPARAMS,
        **algorithm_params,
    )
    name = optimizer.name
    # Total evaluasi = populasi x (1 inisialisasi + jumlah iterasi).
    budget = population_size * (max_iter + 1)
    print(
        f"    {name.upper()}: populasi {population_size} x {max_iter} iterasi "
        f"(+ inisialisasi) = maks {budget} kali latih LSTM"
        + (f", jendela latih 1/{train_stride}" if train_stride > 1 else "")
    )

    # Jalankan pencarian.
    best = optimizer.optimize()

    # Simpan riwayat konvergensi, semua evaluasi, dan hyperparameter terbaik.
    run_name = run_name or f"lstm_{name}"
    search_name = f"{name}_search" if run_name == f"lstm_{name}" else f"{run_name}_search"
    search_dir = new_run_dir(config.RUNS_DIR, search_name)
    pd.DataFrame(optimizer.history).to_csv(search_dir / "history.csv", index=False)
    pd.DataFrame(optimizer.evaluations).to_csv(search_dir / "evaluations.csv", index=False)
    save_json(
        {
            "algorithm": name,
            "best_params": best,
            "best_val_return_rmse": optimizer.best_score,
            "n_unique_candidates": optimizer.n_trainings,
            "n_trained": cache_stats["trained"],
            "dataset_sha256": dataset_hash,
            "n_evaluations": len(optimizer.evaluations),
            "bounds": config.HYPERPARAM_BOUNDS,
            "log_params": list(config.LOG_HYPERPARAMS),
            "population_size": population_size,
            "max_iter": max_iter,
            "train_stride": train_stride,
            "opt_epochs": config.OPT_EPOCHS,
            "device": device,
            "algorithm_params": algorithm_params,
            "seed": config.RANDOM_SEED,
        },
        search_dir / "best_params.json",
    )
    print(
        f"    terbaik: {best} | val return RMSE {optimizer.best_score:.6f} | "
        f"{len(optimizer.evaluations)} evaluasi, {cache_stats['trained']} kali latih baru, "
        f"{cache_stats['cached']} dari cache"
    )
    print(f"    -> {search_dir.relative_to(config.ROOT_DIR)}")
    # Tahap penyaringan cukup sampai skor pencarian, tanpa melatih model final.
    if not train_final:
        return {"optimizer": optimizer, "search_dir": search_dir, **cache_stats}

    # Latih ulang model final dengan hyperparameter terbaik dan epoch penuh.
    print(f"    melatih {run_name} final dengan hyperparameter terbaik:")
    final = train_and_evaluate(run_name, best)
    return {**final, "optimizer": optimizer, "search_dir": search_dir, **cache_stats}


def stage_screen_pso() -> None:
    """Tuning tahap 1 — penyaringan semua kombinasi parameter PSO (w, c1, c2)."""
    from src.optimization import PSOOptimizer

    screen_algorithm(PSOOptimizer, config.PSO_PARAM_GRID, max_velocity=config.PSO_MAX_VELOCITY)


def stage_screen_de() -> None:
    """Tuning tahap 1 — penyaringan semua kombinasi parameter DE (F, CR)."""
    from src.optimization import DEOptimizer

    screen_algorithm(DEOptimizer, config.DE_PARAM_GRID)


def stage_confirm_pso(rank: int | None = None) -> None:
    """Tuning tahap 2 — pencarian penuh untuk kombinasi PSO peringkat `rank` penyaringan."""
    from src.optimization import PSOOptimizer

    confirm_algorithm(
        PSOOptimizer, config.PSO_PARAM_GRID, rank, max_velocity=config.PSO_MAX_VELOCITY
    )


def stage_confirm_de(rank: int | None = None) -> None:
    """Tuning tahap 2 — pencarian penuh untuk kombinasi DE peringkat `rank` penyaringan."""
    from src.optimization import DEOptimizer

    confirm_algorithm(DEOptimizer, config.DE_PARAM_GRID, rank)


def _param_label(params: dict) -> str:
    # Label singkat satu kombinasi, mis. "inertia 0.9 · cognitive 1".
    return " · ".join(f"{k} {v:g}" for k, v in params.items())


def screen_algorithm(optimizer_cls, grid: list[dict], **fixed_params) -> pd.DataFrame:
    """Semua kombinasi dengan anggaran kecil & jendela latih dijarangkan; urut dari skornya."""
    from src.utils.run_store import new_run_dir

    # Jalankan pencarian kecil untuk tiap kombinasi parameter.
    name = optimizer_cls.name
    rows, histories = [], []
    for i, params in enumerate(grid, start=1):
        label = _param_label(params)
        print(f"    ===== penyaringan {name.upper()} {i}/{len(grid)}: {label}")
        result = run_optimization(
            optimizer_cls,
            run_name=f"screen_{name}_{i}",
            population_size=config.SCREEN_POPULATION_SIZE,
            max_iter=config.SCREEN_MAX_ITER,
            train_stride=config.SCREEN_TRAIN_STRIDE,
            train_final=False,
            **params,
            **fixed_params,
        )
        # Catat hyperparameter terbaik dan skor kombinasi ini.
        optimizer = result["optimizer"]
        history = pd.DataFrame(optimizer.history)
        rows.append(
            {
                "kombinasi": i,
                "label": label,
                **params,
                **{f"best_{k}": v for k, v in optimizer.best_params.items()},
                "screen_score": optimizer.best_score,
                "best_iteration": int(
                    history.loc[history["best_score"] == optimizer.best_score, "iteration"].min()
                ),
                "n_candidates": optimizer.n_trainings,
                "n_trained": result["trained"],
                "search_dir": str(result["search_dir"].relative_to(config.ROOT_DIR)),
            }
        )
        histories.append(history.assign(kombinasi=i, label=label))

    # Urutkan dari skor terkecil dan beri peringkat, lalu simpan.
    summary = pd.DataFrame(rows).sort_values("screen_score", ignore_index=True)
    summary.insert(0, "peringkat", range(1, len(summary) + 1))
    out_dir = new_run_dir(config.RESULTS_DIR / "tuning", f"{name}_penyaringan")
    summary.to_csv(out_dir / "summary.csv", index=False)
    pd.concat(histories, ignore_index=True).to_csv(out_dir / "histories.csv", index=False)
    # Tampilkan hasilnya dan perintah untuk lanjut ke tahap konfirmasi.
    print(f"    Hasil penyaringan {name.upper()} (urut dari skor pencarian):")
    print(
        summary.drop(columns=["label", "search_dir"]).to_string(
            index=False, float_format=lambda v: f"{v:.5f}" if abs(v) < 1 else f"{v:.3f}"
        )
    )
    print(f"    -> {out_dir.relative_to(config.ROOT_DIR)}")
    print(f"    Lanjut konfirmasi {config.CONFIRM_TOP} terbaik, satu per satu:")
    for rank in range(1, config.CONFIRM_TOP + 1):
        print(f"      make confirm-{name} RANK={rank}   # {summary.loc[rank - 1, 'label']}")
    return summary


def confirm_algorithm(optimizer_cls, grid: list[dict], rank: int | None, **fixed_params) -> None:
    """Pencarian penuh + model final untuk satu kombinasi; tabel konfirmasi diperbarui."""
    import fcntl
    import json

    import numpy as np

    from src.evaluation.metrics import directional_accuracy
    from src.utils.run_store import latest_run_dir, save_json

    # Ambil kombinasi parameter sesuai peringkat di hasil penyaringan terakhir.
    name = optimizer_cls.name
    if rank is None or not 1 <= rank <= config.CONFIRM_TOP:
        raise SystemExit(f"Tentukan peringkat 1–{config.CONFIRM_TOP}: make confirm-{name} RANK=1")
    screening = latest_run_dir(config.RESULTS_DIR / "tuning", f"{name}_penyaringan")
    if screening is None:
        raise FileNotFoundError(f"Belum ada hasil penyaringan — jalankan make screen-{name}.")
    screened = pd.read_csv(screening / "summary.csv").set_index("peringkat").loc[rank]
    params = {k: float(screened[k]) for k in grid[0]}
    i, label = int(screened["kombinasi"]), screened["label"]
    print(f"    ===== konfirmasi {name.upper()} peringkat {rank} (kombinasi {i}): {label}")

    # Jalankan pencarian penuh dan latih model finalnya.
    result = run_optimization(
        optimizer_cls, run_name=f"confirm_{name}_{i}", **params, **fixed_params
    )
    # Jalankan simulasi trading untuk model final ini.
    optimizer = result["optimizer"]
    history = pd.DataFrame(optimizer.history)
    data = np.load(config.DATASET_NPZ)
    features = pd.read_csv(config.FEATURES_CSV, index_col="datetime", parse_dates=["datetime"])
    bars = pd.read_csv(config.PRICE_CLEAN_CSV, index_col="datetime", parse_dates=["datetime"])
    predictions = np.load(result["run_dir"] / "predictions.npz")
    trading = simulate_trading({label: predictions["y_pred_test"]}, data, features, bars)

    # Rangkum hasil kombinasi ini dalam satu baris.
    row = {
        "kombinasi": i,
        "peringkat_penyaringan": rank,
        "label": label,
        **params,
        **{f"best_{k}": v for k, v in optimizer.best_params.items()},
        "screen_score": float(screened["screen_score"]),
        "search_score": optimizer.best_score,
        "best_iteration": int(
            history.loc[history["best_score"] == optimizer.best_score, "iteration"].min()
        ),
        "n_candidates": optimizer.n_trainings,
        "n_trained": result["trained"],
        "val_return_rmse": result["val_return_rmse"],
        "val_da_t24": directional_accuracy(data["y_val"], predictions["y_pred_val"], -1),
        **{f"test_{k}": result["test"][k] for k in ("MAE", "RMSE", "MAPE", "R2")},
        "test_da_t24": directional_accuracy(data["y_test"], predictions["y_pred_test"], -1),
    }
    # Tambahkan WinRate dan EV untuk tiap rasio RR.
    for t in trading.itertuples(index=False):
        row[f"win_rate_rr{t.rr_ratio:g}"] = t.win_rate
        row[f"ev_rr{t.rr_ratio:g}"] = t.expected_value_r
    row["run_dir"] = str(result["run_dir"].relative_to(config.ROOT_DIR))
    row["screening_dir"] = str(screening.relative_to(config.ROOT_DIR))

    # Satu file per kombinasi; tabel & kurva dibangun ulang dari semua yang sudah selesai.
    # Dikunci: beberapa konfirmasi bisa selesai bersamaan bila dijalankan paralel.
    out_dir = config.RESULTS_DIR / "tuning" / f"{name}_konfirmasi"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "summary.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        save_json(row, out_dir / f"kombinasi_{i}.json")
        history.assign(kombinasi=i, label=label).to_csv(out_dir / f"history_{i}.csv", index=False)
        done = [json.loads(p.read_text()) for p in sorted(out_dir.glob("kombinasi_*.json"))]
        summary = pd.DataFrame(done).sort_values("peringkat_penyaringan", ignore_index=True)
        summary.to_csv(out_dir / "summary.csv", index=False)
        pd.concat(
            [pd.read_csv(p) for p in sorted(out_dir.glob("history_*.csv"))], ignore_index=True
        ).to_csv(out_dir / "histories.csv", index=False)

    # Pemenang sementara = RMSE validasi model final paling kecil.
    best = summary.loc[summary["val_return_rmse"].idxmin()]
    print(f"    Konfirmasi {name.upper()} sejauh ini (dipilih dari RMSE validasi model final):")
    print(
        summary.drop(columns=["label", "run_dir", "screening_dir"]).to_string(
            index=False, float_format=lambda v: f"{v:.5f}" if abs(v) < 1 else f"{v:.3f}"
        )
    )
    print(f"    terbaik sementara: kombinasi {int(best['kombinasi'])} ({best['label']})")
    # Ingatkan peringkat yang belum dikonfirmasi.
    left = sorted(set(range(1, config.CONFIRM_TOP + 1)) - set(summary["peringkat_penyaringan"]))
    if left:
        print("    belum dikonfirmasi: " + ", ".join(f"RANK={r}" for r in left))
    print(f"    -> {out_dir.relative_to(config.ROOT_DIR)}")


def stage_evaluate() -> None:
    """Bab 3.7–3.8 — metrik data uji & simulasi trading untuk run terbaru tiap model."""
    import numpy as np

    from src.evaluation.metrics import (
        compare_models,
        evaluate_rolling_windows,
        naive_baseline_predict,
        stitch_windows_to_timeline,
    )
    from src.evaluation.plots import plot_actual_vs_predicted, plot_convergence
    from src.features import returns_to_price
    from src.utils.run_store import latest_run_dir, new_run_dir, save_json
    from src.utils.wording import Wording

    # Muat data uji dan ubah target return menjadi harga aktual.
    data = np.load(config.DATASET_NPZ)
    anchors, y_test = data["anchor_prices_test"], data["y_test"]
    actual = returns_to_price(anchors, y_test)

    # Ambil prediksi dari run terbaru tiap model resmi.
    predictions, sources = {}, {}
    for label, run_name in config.EVAL_MODELS.items():
        run = latest_run_dir(config.RUNS_DIR, run_name, seed=config.RANDOM_SEED)
        if run is None:
            print(f"    {label}: belum ada run seed {config.RANDOM_SEED} di {run_name}/ — dilewati")
            continue
        saved = np.load(run / "predictions.npz")
        # Pastikan model dilatih dari dataset yang sama.
        if not np.array_equal(saved["anchor_times_test"], data["anchor_times_test"]):
            raise ValueError(
                f"{run} dilatih dari dataset.npz yang berbeda — latih ulang model ini."
            )
        predictions[label] = saved["y_pred_test"]
        sources[label] = str(run.relative_to(config.ROOT_DIR))
    if not predictions:
        raise FileNotFoundError("Belum ada model terlatih — jalankan make baseline / pso / de.")

    # Buat folder hasil dan catat run yang dinilai.
    out_dir = new_run_dir(config.RESULTS_DIR, "evaluation")
    save_json(sources, out_dir / "sources.json")

    # --- Bab 3.8: metrik akurasi -------------------------------------------
    # Bandingkan semua model, ditambah model naif.
    naive = naive_baseline_predict(*y_test.shape)
    with_naive = {"Naif": naive, **predictions}
    table = compare_models(
        actual,
        y_test,
        {name: (returns_to_price(anchors, pred), pred) for name, pred in with_naive.items()},
    )
    table.to_csv(out_dir / "comparison.csv")
    print(f"    Metrik data uji ({len(anchors)} jendela 24 jam):")
    print(table.to_string(float_format=lambda v: f"{v:,.4f}", na_rep="-"))

    # Simpan metrik tiap jendela untuk semua model.
    per_window = [
        evaluate_rolling_windows(actual, returns_to_price(anchors, pred))[1].assign(
            model=name, anchor_time=data["anchor_times_test"]
        )
        for name, pred in with_naive.items()
    ]
    pd.concat(per_window).to_csv(out_dir / "per_window.csv", index=False)

    # Sambung semua jendela uji menjadi satu garis waktu, lalu gambar grafiknya.
    timeline = stitch_windows_to_timeline(
        data["target_times_test"],
        actual,
        {name: returns_to_price(anchors, pred) for name, pred in predictions.items()},
    )
    timeline.to_csv(out_dir / "timeline.csv")
    wording = Wording(config.WORDING_YAML)
    plot_actual_vs_predicted(
        timeline, out_dir / "actual_vs_predicted.png", wording.figure("04_aktual_vs_prediksi")
    )

    # Gambar kurva konvergensi PSO dan DE bila hasil pencariannya ada.
    histories = {}
    for label, search in (("PSO", "pso_search"), ("DE", "de_search")):
        run = latest_run_dir(config.RUNS_DIR, search)
        if run is not None:
            histories[label] = pd.read_csv(run / "history.csv")
    if histories:
        plot_convergence(
            histories, out_dir / "convergence.png", wording.figure("03_konvergensi_pso_de")
        )

    # --- Bab 3.7: simulasi trading -----------------------------------------
    features = pd.read_csv(config.FEATURES_CSV, index_col="datetime", parse_dates=["datetime"])
    bars = pd.read_csv(config.PRICE_CLEAN_CSV, index_col="datetime", parse_dates=["datetime"])
    trading = simulate_trading(predictions, data, features, bars, out_dir)
    trading.to_csv(out_dir / "trading_summary.csv", index=False)
    print("    Simulasi trading (SL = level Fibonacci terdekat, TP = RR x jarak SL):")
    print(
        trading.to_string(
            index=False,
            columns=[
                "model",
                "rr_ratio",
                "signals",
                "skipped",
                "wins",
                "losses",
                "forced",
                "ambiguous",
                "win_rate",
                "expected_value_r",
            ],
            float_format=lambda v: f"{v:.3f}",
            na_rep="-",
        )
    )
    print(f"    -> {out_dir.relative_to(config.ROOT_DIR)}")


def simulate_trading(predictions: dict, data, features, bars, out_dir=None) -> pd.DataFrame:
    """Simulasi trading tiap model untuk semua RR; trades per model disimpan bila out_dir ada."""
    from src.evaluation.trading_simulation import build_signals, simulate_trades, summarize_trades

    # Ulangi untuk tiap model: bentuk sinyal, lalu jalankan di semua rasio RR.
    summaries = []
    for name, pred in predictions.items():
        signals = build_signals(
            data["anchor_times_test"],
            data["anchor_prices_test"],
            pred,
            features[["swing_high", "swing_low"]],
            threshold=config.SIGNAL_THRESHOLD,
        )
        # Tiap rasio RR disimulasikan dengan sinyal yang sama.
        for rr in config.RR_RATIOS:
            trades = simulate_trades(signals, bars, config.FIB_RATIOS, rr)
            if out_dir is not None:
                slug = name.lower().replace("-", "_")
                trades.to_csv(out_dir / f"trades_{slug}_rr{rr:g}.csv")
            summaries.append({"model": name, **summarize_trades(trades, rr)})
    return pd.DataFrame(summaries)


def stage_segment() -> None:
    """Bab IV — performa model resmi per kondisi pasar di data uji (tanpa pelatihan).

    Jendela uji dibagi menurut arah harga t+24 aktual dan volatilitas 24 jam ke depan
    (dibagi di median); ditambah komposisi arah tiap periode data & bias prediksi t+24.
    """
    import numpy as np

    from src.evaluation.segmentation import (
        prediction_bias,
        segment_masks,
        segment_metrics,
        split_drift,
    )
    from src.features import returns_to_price
    from src.utils.run_store import new_run_dir, save_json

    # Muat model resmi dan bagi jendela uji menurut kondisi pasar aktual.
    data = np.load(config.DATASET_NPZ)
    runs = _official_runs(data)
    anchors, y_test = data["anchor_prices_test"], data["y_test"]
    actual = returns_to_price(anchors, y_test)
    masks, threshold = segment_masks(y_test, anchors)

    # Hitung metrik per segmen dan bias prediksi untuk tiap model.
    segments, bias = [], []
    for label, (_, run, _) in runs.items():
        saved = np.load(run / "predictions.npz")
        predicted = returns_to_price(anchors, saved["y_pred_test"])
        segments.append(
            segment_metrics(actual, predicted, y_test, saved["y_pred_test"], masks).assign(
                model=label
            )
        )
        for split in ("val", "test"):
            bias.append(
                {
                    "model": label,
                    "data": split,
                    **prediction_bias(data[f"y_{split}"], saved[f"y_pred_{split}"]),
                }
            )
    # Gabungkan hasilnya, lalu hitung komposisi arah tiap periode data.
    segments = pd.concat(segments, ignore_index=True)
    bias = pd.DataFrame(bias)
    drift = split_drift({s: data[f"y_{s}"] for s in ("train", "val", "test")})

    # Simpan semua tabel dan run yang dipakai.
    out_dir = new_run_dir(config.RESULTS_DIR, "segment")
    segments.to_csv(out_dir / "segments.csv", index=False)
    drift.to_csv(out_dir / "drift.csv", index=False)
    bias.to_csv(out_dir / "bias.csv", index=False)
    save_json(
        {
            "volatility_threshold": threshold,
            "runs": {
                label: str(run.relative_to(config.ROOT_DIR)) for label, (_, run, _) in runs.items()
            },
        },
        out_dir / "sources.json",
    )

    # Tampilkan MAE dan ketepatan arah, segmen sebagai baris dan model sebagai kolom.
    fmt = {"float_format": lambda v: f"{v:.2f}"}
    order = list(dict.fromkeys(segments["segmen"]))
    for metric in ("MAE", "arah_pct"):
        table = segments.pivot(index="segmen", columns="model", values=metric).loc[order]
        table.insert(0, "n", segments.drop_duplicates("segmen").set_index("segmen")["n"])
        print(f"    {metric} uji per segmen (volatilitas dibagi di {threshold * 100:.2f}%):")
        print(table[["n", *runs]].to_string(**fmt))
    print("    komposisi arah t+24 aktual per periode:")
    print(drift.to_string(index=False, **fmt))
    print("    bias prediksi t+24:")
    print(bias.to_string(index=False, **fmt))
    print(f"    -> {out_dir.relative_to(config.ROOT_DIR)}")


def stage_ablation() -> None:
    """Ablasi fitur A0–A3 dengan hyperparameter baseline."""
    import numpy as np

    from src.evaluation.metrics import directional_accuracy
    from src.utils.run_store import new_run_dir

    # Fitur harus sudah dibuat.
    if not config.FEATURES_CSV.exists():
        raise FileNotFoundError(
            f"{config.FEATURES_CSV} belum ada — jalankan --stage build_features."
        )
    features = pd.read_csv(config.FEATURES_CSV, index_col="datetime", parse_dates=["datetime"])

    # Untuk tiap kombinasi: buat dataset dengan fitur itu saja, lalu latih baseline.
    results = {}
    for code, columns in config.ABLATION_FEATURE_SETS.items():
        print(f"    ===== {code}: {len(columns)} fitur")
        path = config.PROCESSED_DIR / f"dataset_ablation_{code}.npz"
        build_dataset(features, columns, path)
        metrics = train_and_evaluate(f"ablation_{code}", config.BASELINE_CONFIG, dataset_path=path)

        # Catat metrik validasi dan uji kombinasi ini.
        data = np.load(path)
        predictions = np.load(metrics["run_dir"] / "predictions.npz")
        results[code] = {
            "n_features": len(columns),
            "val_return_rmse": metrics["val_return_rmse"],
            "val_vs_naive_pct": (metrics["val_return_rmse"] / metrics["val_return_rmse_naive"] - 1)
            * 100,
            "val_da_t24": directional_accuracy(data["y_val"], predictions["y_pred_val"], -1),
            "test_MAE": metrics["test"]["MAE"],
            "test_RMSE": metrics["test"]["RMSE"],
            "test_da_t24": directional_accuracy(data["y_test"], predictions["y_pred_test"], -1),
            "run_dir": str(metrics["run_dir"].relative_to(config.ROOT_DIR)),
        }

    # Simpan dan tampilkan perbandingan A0-A3.
    summary = pd.DataFrame([{"kode": code, **r} for code, r in results.items()])

    out_dir = new_run_dir(config.RESULTS_DIR, "ablation")
    summary.to_csv(out_dir / "summary.csv", index=False)
    print("    Ringkasan ablasi (validasi untuk memilih, uji untuk laporan akhir):")
    print(
        summary.drop(columns=["run_dir"]).to_string(
            index=False, float_format=lambda v: f"{v:.5f}" if abs(v) < 1 else f"{v:.3f}"
        )
    )
    print(f"    -> {out_dir.relative_to(config.ROOT_DIR)}")


def _official_runs(data) -> dict:
    """Run resmi terbaru tiap model EVAL_MODELS: label -> (run_name, run_dir, hyperparams)."""
    import json

    import numpy as np

    from src.utils.run_store import latest_run_dir

    # Untuk tiap model: cari run terbaru, pastikan datasetnya sama, lalu baca hyperparameternya.
    runs = {}
    for label, run_name in config.EVAL_MODELS.items():
        run = latest_run_dir(config.RUNS_DIR, run_name, seed=config.RANDOM_SEED)
        if run is None:
            raise FileNotFoundError(f"Belum ada run resmi {run_name}/ — latih model resminya dulu.")
        saved = np.load(run / "predictions.npz")
        if not np.array_equal(saved["anchor_times_test"], data["anchor_times_test"]):
            raise ValueError(f"{run} dilatih dari dataset.npz yang berbeda — latih ulang.")
        hyperparams = json.loads((run / "config.json").read_text())["hyperparams"]
        runs[label] = (run_name, run, hyperparams)
    return runs


def _compare_variants(variants: dict, data, out_dir) -> pd.DataFrame:
    """Ringkasan varian eksperimen: skill & arah per horizon (validasi), metrik uji, trading.

    variants[nama] = {model, varian, hyperparams, run_dir, val, test, signal}. val/test
    (lebar = horizon yang dibandingkan) untuk metrik; signal untuk trading (arah kolom
    terakhir). Menulis summary.csv, horizon.csv, trading_summary.csv, dan trades ke out_dir.
    """
    import numpy as np

    from src.evaluation.metrics import compare_models, directional_accuracy, return_rmse
    from src.features import returns_to_price

    # Semua varian dibandingkan pada jumlah jam yang sama.
    width = next(iter(variants.values()))["val"].shape[1]
    y_val, y_test = data["y_val"][:, :width], data["y_test"][:, :width]
    anchors = data["anchor_prices_test"]
    # Metrik data uji dalam USD.
    test = compare_models(
        returns_to_price(anchors, y_test),
        y_test,
        {n: (returns_to_price(anchors, v["test"]), v["test"]) for n, v in variants.items()},
    ).rename(columns={"DA_t24": f"DA_t{width}"})  # compare_models: arah kolom terakhir
    # Simulasi trading dengan sinyal masing-masing varian.
    features = pd.read_csv(config.FEATURES_CSV, index_col="datetime", parse_dates=["datetime"])
    bars = pd.read_csv(config.PRICE_CLEAN_CSV, index_col="datetime", parse_dates=["datetime"])
    trading = simulate_trading(
        {n: v["signal"] for n, v in variants.items()}, data, features, bars, out_dir
    )

    # Jam yang ditampilkan di ringkasan, dan RMSE prediksi nol sebagai pembanding skill.
    report = [h for h in config.EXPERIMENT_REPORT_HORIZONS if h <= width]
    zero_rmse = np.sqrt((y_val**2).mean(axis=0))
    rows, horizon_rows = [], []
    for name, v in variants.items():
        # RMSE per horizon untuk naskah; skill (vs prediksi return 0) hanya alat analisis.
        rmse = np.sqrt(((y_val - v["val"]) ** 2).mean(axis=0))
        skill = (1 - rmse / zero_rmse) * 100
        da = [directional_accuracy(y_val, v["val"], h) for h in range(width)]
        horizon_rows += [
            {
                "model": v["model"],
                "varian": v["varian"],
                "horizon": h + 1,
                "val_rmse": r,
                "val_skill_pct": sk,
                "val_da": d,
            }
            for h, (r, sk, d) in enumerate(zip(rmse, skill, da, strict=True))
        ]
        # Satu baris ringkasan per varian: metrik validasi, uji, dan trading.
        val_rmse = return_rmse(y_val, v["val"])
        row = {
            "model": v["model"],
            "varian": v["varian"],
            **v["hyperparams"],
            "val_return_rmse": val_rmse,
            "val_skill_pct": (1 - val_rmse / return_rmse(y_val, np.zeros_like(y_val))) * 100,
            **{f"val_rmse_t{h}": rmse[h - 1] for h in report},
            **{f"val_skill_t{h}": skill[h - 1] for h in report},
            **{f"val_da_t{h}": da[h - 1] for h in report},
            **{f"test_{k}": x for k, x in test.loc[name].items()},
        }
        for t in trading[trading["model"] == name].itertuples(index=False):
            row[f"win_rate_rr{t.rr_ratio:g}"] = t.win_rate
            row[f"ev_rr{t.rr_ratio:g}"] = t.expected_value_r
        row["run_dir"] = str(v["run_dir"].relative_to(config.ROOT_DIR))
        rows.append(row)

    # Simpan dan tampilkan ringkasannya.
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(horizon_rows).to_csv(out_dir / "horizon.csv", index=False)
    trading.to_csv(out_dir / "trading_summary.csv", index=False)
    print(
        summary.drop(columns=["run_dir"])
        .set_index(["model", "varian"])
        .T.to_string(float_format=lambda x: f"{x:.5f}" if abs(x) < 1 else f"{x:.3f}")
    )
    return summary


def stage_horizon() -> None:
    """Eksperimen horizon: model khusus t+1..t+H dibanding model resmi t+24.

    Dataset = dataset.npz dengan target dipotong ke H kolom pertama, jadi X dan semua
    jendela identik; yang berbeda hanya panjang output. Hyperparameter dari run resmi.
    Metrik dibandingkan di horizon 1..H (prediksi model resmi ikut dipotong). Trading:
    model resmi dengan sinyal t+24 dan t+H, model baru dengan sinyal t+H.
    Run h{H}_* & dataset_h{H}.npz terpisah; model & dataset resmi tidak disentuh.
    """
    import numpy as np

    from src.utils.run_store import new_run_dir

    # Pastikan semua data yang dibutuhkan sudah ada.
    for path in (config.DATASET_NPZ, config.FEATURES_CSV, config.PRICE_CLEAN_CSV):
        if not path.exists():
            raise FileNotFoundError(f"{path} belum ada — jalankan --stage build_features.")
    data = np.load(config.DATASET_NPZ)
    h = config.HORIZON_EXPERIMENT
    if not 1 <= h < data["y_train"].shape[1]:
        raise ValueError(f"HORIZON_EXPERIMENT harus 1..{data['y_train'].shape[1] - 1}")
    # Buat dataset baru: input sama, target dipotong sampai jam ke-h.
    path = config.PROCESSED_DIR / f"dataset_h{h}.npz"
    np.savez_compressed(
        path,
        **{
            k: data[k][:, :h] if k.startswith(("y_", "target_times_")) else data[k]
            for k in data.files
        },
    )
    print(f"    dataset t+{h}: {path.relative_to(config.ROOT_DIR)} (X & jendela = dataset.npz)")

    variants = {}  # per model: resmi sinyal t+24, resmi sinyal t+H, model t+H
    for label, (run_name, run, hyperparams) in _official_runs(data).items():
        print(f"    ===== {label} t+{h}")
        # Latih model khusus horizon pendek dengan hyperparameter model resminya.
        metrics = train_and_evaluate(f"h{h}_{run_name}", hyperparams, dataset_path=path)
        official = np.load(run / "predictions.npz")
        new = np.load(metrics["run_dir"] / "predictions.npz")
        common = {"model": label, "hyperparams": hyperparams}
        # Prediksi model resmi dipotong supaya bisa dibandingkan di jam yang sama.
        val, test = official["y_pred_val"][:, :h], official["y_pred_test"][:, :h]
        # Varian 1: model resmi, sinyal dari t+24.
        variants[f"{label}-t24"] = {
            **common,
            "varian": "resmi t+24, sinyal t+24",
            "kunci": "resmi",
            "run_dir": run,
            "val": val,
            "test": test,
            "signal": official["y_pred_test"],
        }
        # Varian 2: model resmi, sinyal dari jam ke-h.
        variants[f"{label}-t24-s{h}"] = {
            **common,
            "varian": f"resmi t+24, sinyal t+{h}",
            "kunci": "resmi_pendek",
            "run_dir": run,
            "val": val,
            "test": test,
            "signal": test,
        }
        # Varian 3: model khusus horizon pendek.
        variants[f"{label}-t{h}"] = {
            **common,
            "varian": f"model t+{h}",
            "kunci": "baru",
            "run_dir": metrics["run_dir"],
            "val": new["y_pred_val"],
            "test": new["y_pred_test"],
            "signal": new["y_pred_test"],
        }

    # Bandingkan ketiga varian dan simpan hasilnya.
    out_dir = new_run_dir(config.RESULTS_DIR, "horizon")
    print(
        f"    Ringkasan horizon (metrik di t+1..t+{h} untuk semua varian; dipilih dari "
        "validasi; skill = vs prediksi return 0, hanya alat analisis):"
    )
    summary = _compare_variants(variants, data, out_dir)

    # Grafik: perubahan RMSE per horizon, arah validasi per horizon, WinRate per varian.
    from src.evaluation import plots
    from src.evaluation.metrics import directional_accuracy, rmse_per_horizon
    from src.features import returns_to_price
    from src.utils.wording import Wording

    wording = Wording(config.WORDING_YAML)
    anchors, y_val = data["anchor_prices_test"], data["y_val"][:, :h]
    actual = returns_to_price(anchors, data["y_test"][:, :h])
    change, direction, winrate = {}, {}, {}
    for label in config.EVAL_MODELS:
        # Hitung perubahan RMSE model baru terhadap model resmi, per jam.
        off, new = variants[f"{label}-t24"], variants[f"{label}-t{h}"]
        val_rmse = {
            k: np.sqrt(((y_val - v["val"]) ** 2).mean(axis=0))
            for k, v in (("off", off), ("new", new))
        }
        test_rmse = {
            k: rmse_per_horizon(actual, returns_to_price(anchors, v["test"]))
            for k, v in (("off", off), ("new", new))
        }
        change[label] = {
            "validasi": val_rmse["new"] / val_rmse["off"] - 1,
            "uji": test_rmse["new"] / test_rmse["off"] - 1,
        }
        # Ketepatan arah per jam untuk kedua model.
        direction[label] = {
            k: [directional_accuracy(y_val, v["val"], i) for i in range(h)]
            for k, v in (("resmi", off), ("baru", new))
        }
    # Susun WinRate per model, varian, dan rasio RR.
    for v, row in zip(variants.values(), summary.itertuples(index=False), strict=True):
        winrate.setdefault(v["model"], {})[v["kunci"]] = {
            rr: getattr(row, f"win_rate_rr{rr:g}") for rr in config.RR_RATIOS
        }
    # Gambar ketiga grafik ke folder hasil.
    for fn, name, values in (
        (plots.plot_horizon_rmse_change, "h1_perubahan_rmse", change),
        (plots.plot_horizon_direction, "h2_arah_validasi", direction),
        (plots.plot_horizon_winrate, "h3_winrate", winrate),
    ):
        fn(values, h, out_dir / f"{name}.png", wording.figure(name))
    print("    grafik: h1_perubahan_rmse.png, h2_arah_validasi.png, h3_winrate.png")
    print(f"    -> {out_dir.relative_to(config.ROOT_DIR)}")


def stage_window_search() -> None:
    """Cari panjang window input dengan konfigurasi baseline; pilih dari RMSE validasi.

    Semua kandidat memakai anchor pertama yang sama, jadi dinilai pada jendela
    validasi & uji yang identik. Swing Fibonacci tetap FIB_WINDOW_HOURS.
    """
    import numpy as np

    from src.evaluation.metrics import directional_accuracy
    from src.utils.run_store import new_run_dir

    # Pastikan fitur dan harga bersih sudah ada.
    for path in (config.FEATURES_CSV, config.PRICE_CLEAN_CSV):
        if not path.exists():
            raise FileNotFoundError(f"{path} belum ada — jalankan --stage build_features.")
    features = pd.read_csv(config.FEATURES_CSV, index_col="datetime", parse_dates=["datetime"])
    bars = pd.read_csv(config.PRICE_CLEAN_CSV, index_col="datetime", parse_dates=["datetime"])
    # Anchor pertama disamakan dengan window terpanjang, supaya jendelanya sama.
    first_anchor = max(config.WINDOW_CANDIDATES) - 1

    # Untuk tiap panjang window: buat dataset, latih baseline, lalu catat hasilnya.
    rows, trading = [], []
    for window in config.WINDOW_CANDIDATES:
        print(f"    ===== window {window} bar ({window / 23:g} hari trading)")
        path = config.PROCESSED_DIR / f"dataset_window_{window}.npz"
        build_dataset(features, path=path, seq_len=window, first_anchor=first_anchor)
        metrics = train_and_evaluate(f"window_{window}", config.BASELINE_CONFIG, dataset_path=path)

        data = np.load(path)
        predictions = np.load(metrics["run_dir"] / "predictions.npz")
        test = metrics["test"]
        rows.append(
            {
                "window": window,
                "hari": window / 23,
                "n_train": len(data["y_train"]),
                "n_val": len(data["y_val"]),
                "n_test": len(data["y_test"]),
                "epochs_run": metrics["epochs_run"],
                "best_epoch": metrics["best_epoch"],
                "val_return_rmse": metrics["val_return_rmse"],
                "val_vs_naive_pct": (
                    metrics["val_return_rmse"] / metrics["val_return_rmse_naive"] - 1
                )
                * 100,
                "val_da_t24": directional_accuracy(data["y_val"], predictions["y_pred_val"], -1),
                **{f"test_{k}": test[k] for k in ("MAE", "RMSE", "MAPE", "R2")},
                "test_da_t24": directional_accuracy(data["y_test"], predictions["y_pred_test"], -1),
                "run_dir": str(metrics["run_dir"].relative_to(config.ROOT_DIR)),
            }
        )
        # Simulasi trading untuk window ini.
        summary = simulate_trading(
            {f"window_{window}": predictions["y_pred_test"]}, data, features, bars
        )
        trading.append(summary.assign(window=window))

    # Pilih window dengan RMSE validasi terkecil, lalu gabungkan WinRate ke ringkasan.
    summary = pd.DataFrame(rows)
    trades = pd.concat(trading, ignore_index=True)
    best = summary.loc[summary["val_return_rmse"].idxmin()]
    for rr in config.RR_RATIOS:
        part = trades[trades["rr_ratio"] == rr].set_index("window")
        summary[f"win_rate_rr{rr:g}"] = summary["window"].map(part["win_rate"])
        summary[f"ev_rr{rr:g}"] = summary["window"].map(part["expected_value_r"])

    # Simpan dan tampilkan hasilnya.
    out_dir = new_run_dir(config.RESULTS_DIR, "window_search")
    summary.to_csv(out_dir / "summary.csv", index=False)
    trades.to_csv(out_dir / "trading.csv", index=False)
    print(
        f"    Ringkasan window (dipilih dari RMSE validasi; "
        f"{int(best['n_test'])} jendela uji yang sama):"
    )
    print(
        summary.drop(columns=["run_dir"]).to_string(
            index=False, float_format=lambda v: f"{v:.5f}" if abs(v) < 1 else f"{v:.3f}"
        )
    )
    print(
        f"    terbaik: window {int(best['window'])} bar "
        f"(val return RMSE {best['val_return_rmse']:.6f})"
    )
    print(f"    -> {out_dir.relative_to(config.ROOT_DIR)}")


def stage_window_diagnostic() -> None:
    """Kenapa hasil window search hampir identik: memori efektif LSTM baseline (tanpa pelatihan).

    Pada data validasi dataset.npz: (1) uji sensitivitas — langkah input selain k jam
    terakhir diganti rata-rata, ukur perubahan prediksi; (2) forget gate — rumus LSTM
    dijalankan ulang dari bobot model untuk membaca aktivasinya.
    """
    import os

    # Sembunyikan log TensorFlow yang tidak perlu.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import keras
    import numpy as np

    from src.evaluation.window_diagnostic import (
        forget_gate_activations,
        memory_sensitivity,
        summarize_forget_gate,
    )
    from src.utils.run_store import latest_run_dir, new_run_dir, save_json

    # Muat data validasi dan run baseline terbaru, lalu pastikan datasetnya cocok.
    data = np.load(config.DATASET_NPZ)
    X_val = data["X_val"]
    run = latest_run_dir(config.RUNS_DIR, config.EVAL_MODELS["Baseline"], seed=config.RANDOM_SEED)
    if run is None:
        raise FileNotFoundError("Belum ada run baseline — jalankan make baseline.")
    saved = np.load(run / "predictions.npz")
    if not np.array_equal(saved["anchor_times_test"], data["anchor_times_test"]):
        raise ValueError(f"{run} dilatih dari dataset.npz yang berbeda — latih ulang.")

    # Ambil bobot lapisan LSTM dari model yang tersimpan.
    model = keras.models.load_model(run / "model.keras")
    lstm = next(layer for layer in model.layers if isinstance(layer, keras.layers.LSTM))
    kernel, recurrent, bias = (np.asarray(w) for w in lstm.get_weights())

    # Uji 1: seberapa besar prediksi berubah bila input lama dihapus.
    sensitivity = memory_sensitivity(
        lambda X: model.predict(X, verbose=0, batch_size=256),
        X_val,
        config.WINDOW_DIAG_KEEP_STEPS,
    )
    # Uji 2: baca nilai forget gate tiap unit.
    forget = forget_gate_activations(kernel, recurrent, bias, X_val)
    summary, per_unit = summarize_forget_gate(
        forget, bias, config.WINDOW_DIAG_LAST_STEPS, config.WINDOW_DIAG_DECAY_HOURS
    )

    # Simpan hasil kedua uji dan sumber datanya.
    out_dir = new_run_dir(config.RESULTS_DIR, "window_diagnostic")
    sensitivity.to_csv(out_dir / "sensitivity.csv", index=False)
    pd.DataFrame([{"units": recurrent.shape[0], **summary}]).to_csv(
        out_dir / "forget_gate.csv", index=False
    )
    per_unit.to_csv(out_dir / "forget_gate_per_unit.csv", index=False)
    save_json(
        {
            "data": "X_val dataset.npz",
            "n_val": int(len(X_val)),
            "seq_len": int(X_val.shape[1]),
            "keep_steps": list(config.WINDOW_DIAG_KEEP_STEPS),
            "last_steps": config.WINDOW_DIAG_LAST_STEPS,
            "run": str(run.relative_to(config.ROOT_DIR)),
        },
        out_dir / "sources.json",
    )

    # Tampilkan ringkasan di terminal.
    print(f"    Baseline ({run.relative_to(config.ROOT_DIR)}), {len(X_val)} jendela validasi")
    print(
        "    sensitivitas: "
        + " | ".join(
            f"{int(r.jam_dipertahankan)} j -> {r.perubahan_pct:.2f}%"
            for r in sensitivity.itertuples()
        )
    )
    print(
        f"    forget gate {summary['forget_rata2']:.3f} "
        f"(per unit {summary['unit_min']:.3f}–{summary['unit_maks']:.3f}, "
        f">0,8: {summary['unit_gt_0_8']}/{recurrent.shape[0]}), "
        f"bias {summary['bias_forget_rata2']:.3f}, "
        + ", ".join(
            f"sisa {k} j {summary[f'sisa_{k}j_rata2']:.1e}" for k in config.WINDOW_DIAG_DECAY_HOURS
        )
    )
    print(f"    -> {out_dir.relative_to(config.ROOT_DIR)}")


def stage_figures() -> None:
    """Buat ulang 11 grafik skripsi ke results/figures/ dari run terbaru."""
    import json

    import numpy as np

    from src.evaluation import plots
    from src.evaluation.metrics import (
        directional_accuracy_by_actual,
        rmse_per_horizon,
        stitch_windows_to_timeline,
    )
    from src.features import returns_to_price
    from src.preprocessing import time_series_split
    from src.utils.run_store import latest_run_dir
    from src.utils.wording import Wording

    # made = grafik yang dibuat, skipped = grafik yang dilewati beserta alasannya.
    out = config.FIGURES_DIR
    made, skipped = [], []
    wording = Wording(config.WORDING_YAML)
    fig = wording.figure

    # 1. Harga + periode data
    features = pd.read_csv(config.FEATURES_CSV, index_col="datetime", parse_dates=["datetime"])
    parts = time_series_split(features, config.TRAIN_RATIO, config.VAL_RATIO, config.TEST_RATIO)
    text = fig("01_harga_periode")
    periods = text.common_text("periode")
    segments = []
    for key, part in zip(("latih", "validasi", "uji"), parts, strict=True):
        # Hitung perubahan harga dari awal sampai akhir periode untuk labelnya.
        change = f"{(part['close'].iloc[-1] / part['close'].iloc[0] - 1) * 100:+.0f}"
        label = text("label_periode", periode=periods[key], perubahan=change.replace("-", "−"))
        segments.append({"label": label, "start": part.index[0], "end": part.index[-1]})
    made.append(
        plots.plot_price_splits(features["close"], segments, out / "01_harga_periode.png", text)
    )

    # Data prediksi tiap model (run terbaru seed aktif)
    data = np.load(config.DATASET_NPZ)
    anchors, y_test = data["anchor_prices_test"], data["y_test"]
    actual = returns_to_price(anchors, y_test)
    runs, predictions = {}, {}
    for label, run_name in config.EVAL_MODELS.items():
        run = latest_run_dir(config.RUNS_DIR, run_name, seed=config.RANDOM_SEED)
        if run is None:
            continue
        saved = np.load(run / "predictions.npz")
        if not np.array_equal(saved["anchor_times_test"], data["anchor_times_test"]):
            raise ValueError(f"{run} dilatih dari dataset.npz yang berbeda — latih ulang.")
        runs[label], predictions[label] = run, saved["y_pred_test"]

    # 2. Kurva loss baseline
    if "Baseline" in runs:
        history = pd.read_csv(runs["Baseline"] / "history.csv")
        best = json.loads((runs["Baseline"] / "metrics.json").read_text())["best_epoch"]
        made.append(
            plots.plot_loss_curve(
                history, best, out / "02_loss_baseline.png", fig("02_loss_baseline")
            )
        )
    else:
        skipped.append("02 kurva loss (belum ada run baseline)")

    # 3. Konvergensi PSO vs DE
    histories = {}
    for label, search in (("PSO", "pso_search"), ("DE", "de_search")):
        run = latest_run_dir(config.RUNS_DIR, search)
        if run is not None:
            histories[label] = pd.read_csv(run / "history.csv")
    if histories:
        made.append(
            plots.plot_convergence(
                histories, out / "03_konvergensi_pso_de.png", fig("03_konvergensi_pso_de")
            )
        )
    else:
        skipped.append("03 konvergensi (belum ada hasil PSO/DE)")

    if predictions:
        prices = {name: returns_to_price(anchors, pred) for name, pred in predictions.items()}
        # 4. Aktual vs prediksi
        timeline = stitch_windows_to_timeline(data["target_times_test"], actual, prices)
        made.append(
            plots.plot_actual_vs_predicted(
                timeline, out / "04_aktual_vs_prediksi.png", fig("04_aktual_vs_prediksi")
            )
        )
        # 5. RMSE per horizon
        rmse = {name: rmse_per_horizon(actual, p) for name, p in prices.items()}
        made.append(
            plots.plot_rmse_per_horizon(
                rmse, out / "05_rmse_per_horizon.png", fig("05_rmse_per_horizon")
            )
        )
        # 6. Ketepatan arah saat naik vs turun
        accuracy = {
            name: directional_accuracy_by_actual(y_test, pred) for name, pred in predictions.items()
        }
        made.append(
            plots.plot_direction_by_condition(
                accuracy, out / "06_arah_naik_turun.png", fig("06_arah_naik_turun")
            )
        )
    else:
        skipped.append("04-06 (belum ada model terlatih)")

    # 7. WinRate per model dan rasio RR (dari make evaluate terakhir)
    evaluation = latest_run_dir(config.RESULTS_DIR, "evaluation")
    expected = {k: str(v.relative_to(config.ROOT_DIR)) for k, v in runs.items()}
    if evaluation is None:
        skipped.append("07 WinRate (jalankan make evaluate dulu)")
    elif json.loads((evaluation / "sources.json").read_text()) != expected:
        skipped.append("07 WinRate (evaluate terakhir memakai model lama, jalankan make evaluate)")
    else:
        trading = pd.read_csv(evaluation / "trading_summary.csv")
        made.append(plots.plot_winrate(trading, out / "07_winrate.png", fig("07_winrate")))

    # 8. Ablasi
    ablation = latest_run_dir(config.RESULTS_DIR, "ablation")
    if ablation is None:
        skipped.append("08 ablasi (jalankan make ablation dulu)")
    else:
        summary = pd.read_csv(ablation / "summary.csv")
        made.append(plots.plot_ablation(summary, out / "08_ablasi.png", fig("08_ablasi")))

    # 9. Pencarian window input
    window = latest_run_dir(config.RESULTS_DIR, "window_search")
    if window is None:
        skipped.append("09 window (jalankan make window dulu)")
    else:
        summary = pd.read_csv(window / "summary.csv")
        made.append(
            plots.plot_window_search(
                summary, config.SEQUENCE_LENGTH, out / "09_window.png", fig("09_window")
            )
        )

    # 10–11. Tuning parameter PSO & DE (penyaringan, konfirmasi)
    tuning = config.RESULTS_DIR / "tuning"
    screened = {
        algo: run
        for algo in ("pso", "de")
        if (run := latest_run_dir(tuning, f"{algo}_penyaringan")) is not None
    }
    if screened:
        tables = {algo: pd.read_csv(run / "summary.csv") for algo, run in screened.items()}
        made.append(
            plots.plot_screening(
                tables, config.CONFIRM_TOP, out / "10_penyaringan.png", fig("10_penyaringan")
            )
        )
    else:
        skipped.append("10 penyaringan (jalankan make screen-pso / screen-de dulu)")
    confirmed = {
        algo: tuning / f"{algo}_konfirmasi"
        for algo in ("pso", "de")
        if (tuning / f"{algo}_konfirmasi" / "summary.csv").exists()
    }
    if confirmed:
        results = {
            algo: (pd.read_csv(d / "summary.csv"), pd.read_csv(d / "histories.csv"))
            for algo, d in confirmed.items()
        }
        made.append(plots.plot_tuning(results, out / "11_konfirmasi.png", fig("11_konfirmasi")))
    else:
        skipped.append("11 konfirmasi (jalankan make confirm-pso / confirm-de dulu)")

    # Tampilkan daftar grafik yang dibuat dan yang dilewati.
    for path in made:
        print(f"    ✓ {path.relative_to(config.ROOT_DIR)}")
    for reason in skipped:
        print(f"    – dilewati: {reason}")


def stage_tables() -> None:
    """Tulis semua tabel Bab IV ke results/tables/ (CSV + semua_tabel.md) dari run terbaru."""
    import json

    import numpy as np

    from src.data_collection import load_macro_data, load_price_data, load_release_history
    from src.evaluation import tables as T
    from src.features import first_release_changes, returns_to_price
    from src.preprocessing import (
        apply_scaler,
        clean_price_data,
        fit_scaler,
        list_filled_gaps,
        out_of_range_share,
        time_series_split,
    )
    from src.utils.run_store import latest_run_dir
    from src.utils.wording import Wording

    # made = tabel yang akan ditulis, skipped = tabel yang dilewati beserta alasannya.
    wording = Wording(config.WORDING_YAML)
    made: list[T.Table] = []
    skipped: list[str] = []

    def rel(path) -> str:
        # Path relatif terhadap folder proyek, untuk kolom sumber.
        return str(path.relative_to(config.ROOT_DIR))

    def add(name: str, source: str, build, wording_name: str | None = None, **title_values):
        # Ambil teks tabel dari wording.yaml, bangun isinya, lalu masukkan ke daftar.
        text = wording.table(wording_name or name)
        made.append(T.make_table(name, text, source, build(text), **title_values))

    # --- Data & preprocessing ----------------------------------------------
    # Muat data mentah untuk ringkasan dataset.
    raw = load_price_data(config.PRICE_RAW_CSV)
    macro = load_macro_data(config.MACRO_RAW_CSV)
    vintages = load_release_history(config.CPI_VINTAGES_CSV)
    n_releases = len(first_release_changes(vintages, config.MACRO_START_DATE))
    add(
        "ringkasan_dataset",
        "data/raw/",
        lambda t: T.dataset_summary(
            raw, macro, vintages, n_releases, config.TICKER, config.FRED_SERIES, t
        ),
    )
    # Ulangi cleaning untuk mendapatkan angka missing value dan daftar lubangnya.
    clean, stats = clean_price_data(
        raw,
        freq=config.INTERVAL,
        market_tz=config.MARKET_TZ,
        daily_close_hour=config.MARKET_DAILY_CLOSE_HOUR,
        daily_reopen_hour=config.MARKET_DAILY_REOPEN_HOUR,
        max_gap_bars=config.MAX_FFILL_BARS,
    )
    add("missing_value", rel(config.PRICE_RAW_CSV), lambda t: T.missing_value_table(stats, t))
    gaps = list_filled_gaps(clean)
    add(
        "lubang_diisi",
        rel(config.PRICE_RAW_CSV),
        lambda t: T.filled_gaps_table(gaps, config.MARKET_TZ, t),
    )

    # Pembagian data dan proporsi nilai yang keluar dari rentang data latih.
    features = pd.read_csv(config.FEATURES_CSV, index_col="datetime", parse_dates=["datetime"])
    parts = dict(
        zip(
            ("latih", "validasi", "uji"),
            time_series_split(features, config.TRAIN_RATIO, config.VAL_RATIO, config.TEST_RATIO),
            strict=True,
        )
    )
    add("pembagian_data", rel(config.FEATURES_CSV), lambda t: T.split_table(parts, t))
    # Level harga dan makro ikut diperiksa walaupun tidak dipakai model.
    levels = ["close", "ema_10", "swing_high", "swing_low", "dxy", "fed_funds"]
    columns = levels + [c for c in config.FEATURE_COLUMNS if c not in levels]
    scaler = fit_scaler(parts["latih"], columns, config.FEATURE_RANGE)
    shares = {
        key: out_of_range_share(apply_scaler(scaler, parts[key]), columns)
        for key in ("validasi", "uji")
    }
    add(
        "di_luar_rentang",
        rel(config.FEATURES_CSV),
        lambda t: T.out_of_range_table(shares, config.FEATURE_COLUMNS, config.CLIP_COLUMNS, t),
    )
    # Korelasi fitur Fibonacci: versi yang dipakai (mutlak) dan versi bertanda.
    for signed, name in ((False, "korelasi_fibonacci"), (True, "korelasi_fibonacci_bertanda")):
        add(
            name,
            rel(config.FEATURES_CSV),
            lambda t, signed=signed: T.fib_correlation(features, config.FIB_RATIOS, signed, t),
        )
    # Ukuran data sekuensial tiap bagian.
    data = np.load(config.DATASET_NPZ)
    strides = {
        "train": config.TRAIN_STRIDE_HOURS,
        "val": config.TRAIN_STRIDE_HOURS,
        "test": config.EVAL_STRIDE_HOURS,
    }
    add(
        "dimensi_sekuensial",
        rel(config.DATASET_NPZ),
        lambda t: T.sequence_dims(data, parts, strides, t),
    )

    # --- Prediksi model resmi ---------------------------------------------
    runs, preds_val, preds_test = {}, {}, {}
    # Ambil prediksi run terbaru tiap model resmi.
    for label, run_name in config.EVAL_MODELS.items():
        run = latest_run_dir(config.RUNS_DIR, run_name, seed=config.RANDOM_SEED)
        if run is None:
            continue
        saved = np.load(run / "predictions.npz")
        if not np.array_equal(saved["anchor_times_test"], data["anchor_times_test"]):
            raise ValueError(f"{run} dilatih dari dataset.npz yang berbeda — latih ulang.")
        runs[label] = run
        preds_val[label], preds_test[label] = saved["y_pred_val"], saved["y_pred_test"]

    # Konfigurasi dan hasil baseline, termasuk RMSE per jam di data validasi.
    if "Baseline" in runs:
        run = runs["Baseline"]
        settings = json.loads((run / "config.json").read_text())
        metrics = json.loads((run / "metrics.json").read_text())
        add(
            "baseline",
            rel(run),
            lambda t: T.baseline_table(
                settings["hyperparams"], metrics, settings, data["y_val"], preds_val["Baseline"], t
            ),
        )
        add(
            "rmse_horizon_validasi",
            rel(run),
            lambda t: T.horizon_rmse_return(data["y_val"], preds_val["Baseline"], t),
        )
    else:
        skipped.append("baseline (jalankan make baseline)")

    # Hasil pencarian panjang window.
    window = latest_run_dir(config.RESULTS_DIR, "window_search")
    if window is not None:
        w = pd.read_csv(window / "summary.csv")
        keys = list(wording.table("window").entries["kolom"])
        add(
            "window",
            rel(window),
            lambda t: T.select(
                w, keys, t, percent=["val_da_t24", "test_da_t24", "win_rate_rr1", "win_rate_rr2"]
            ),
        )
    else:
        skipped.append("window (jalankan make window)")

    # --- Optimasi & tuning -------------------------------------------------
    # Rangkum hasil pencarian dan model final PSO dan DE.
    rows = []
    for algo in ("pso", "de"):
        search = latest_run_dir(config.RUNS_DIR, f"{algo}_search")
        final = runs.get(f"LSTM-{algo.upper()}")
        if search is None or final is None:
            continue
        best = json.loads((search / "best_params.json").read_text())
        history = pd.read_csv(search / "history.csv")
        metrics = json.loads((final / "metrics.json").read_text())
        rows.append(
            {
                "algoritma": algo.upper(),
                **best["algorithm_params"],
                "units": best["best_params"]["units"],
                "dropout": best["best_params"]["dropout"],
                "learning_rate": best["best_params"]["learning_rate"],
                "search_score": best["best_val_return_rmse"],
                "best_iteration": int(history.loc[history["best_score"].idxmin(), "iteration"]),
                "epochs_run": metrics["epochs_run"],
                "best_epoch": metrics["best_epoch"],
                "val_rmse_final": metrics["val_return_rmse"],
            }
        )
    if rows:
        add(
            "hasil_optimasi",
            "results/models/*_search, lstm_*",
            lambda t: T.optimization_table(rows, t),
        )
    else:
        skipped.append("hasil_optimasi (jalankan make pso / make de)")

    # Tabel penyaringan dan konfirmasi untuk tiap algoritma.
    tuning = config.RESULTS_DIR / "tuning"
    percent = ["val_da_t24", "test_da_t24", "win_rate_rr1", "win_rate_rr2"]
    for algo in ("pso", "de"):
        params = list(config.PSO_PARAM_GRID[0] if algo == "pso" else config.DE_PARAM_GRID[0])
        name = wording.table("penyaringan").model(algo.upper())
        screened = latest_run_dir(tuning, f"{algo}_penyaringan")
        if screened is not None:
            s_ = pd.read_csv(screened / "summary.csv")
            if "n_candidates" not in s_:  # penyaringan sebelum kolom ini ada
                s_["n_candidates"] = [
                    json.loads((config.ROOT_DIR / d / "best_params.json").read_text())[
                        "n_unique_candidates"
                    ]
                    for d in s_["search_dir"]
                ]
            keys = ["peringkat", "kombinasi", *params]
            keys += [k for k in wording.table("penyaringan").entries["kolom"] if k not in keys]
            add(
                f"penyaringan_{algo}",
                rel(screened),
                lambda t, s_=s_, keys=keys: T.select(s_, keys, t),
                "penyaringan",
                algoritma=name,
            )
        confirm = tuning / f"{algo}_konfirmasi" / "summary.csv"
        if confirm.exists():
            c_ = pd.read_csv(confirm)
            keys = ["peringkat_penyaringan", "kombinasi", *params]
            keys += [k for k in wording.table("konfirmasi").entries["kolom"] if k not in keys]
            add(
                f"konfirmasi_{algo}",
                rel(confirm.parent),
                lambda t, c_=c_, keys=keys: T.select(c_, keys, t, percent=percent),
                "konfirmasi",
                algoritma=name,
            )
    if latest_run_dir(tuning, "pso_penyaringan") is None:
        skipped.append("penyaringan/konfirmasi (jalankan make screen-pso / screen-de)")

    # --- Evaluasi data uji & trading ---------------------------------------
    if preds_test:
        # RMSE per jam dan perilaku prediksi di data uji.
        actual = returns_to_price(data["anchor_prices_test"], data["y_test"])
        prices = {n: returns_to_price(data["anchor_prices_test"], p) for n, p in preds_test.items()}
        add(
            "rmse_horizon_uji",
            "predictions.npz model resmi",
            lambda t: T.horizon_rmse_price(actual, prices, t),
        )
        add(
            "perilaku_prediksi",
            "predictions.npz model resmi",
            lambda t: T.prediction_behavior(
                data["y_val"], data["y_test"], preds_val, preds_test, t
            ),
        )
    # Metrik uji dan trading dari hasil make evaluate terakhir.
    evaluation = latest_run_dir(config.RESULTS_DIR, "evaluation")
    expected = {k: rel(v) for k, v in runs.items()}
    if evaluation is None:
        skipped.append("metrik uji & trading (jalankan make evaluate)")
    elif json.loads((evaluation / "sources.json").read_text()) != expected:
        # Evaluasi terakhir dihitung dari model lama, jadi tidak dipakai.
        skipped.append("metrik uji & trading (evaluate terakhir memakai model lama; make evaluate)")
    else:
        comparison = pd.read_csv(evaluation / "comparison.csv")
        comparison = comparison[comparison["model"] != "Naif"]
        keys = list(wording.table("metrik_uji").entries["kolom"])
        add(
            "metrik_uji",
            rel(evaluation),
            lambda t: T.select(comparison, keys, t, percent=["DA_t24", "DA_all"]),
        )
        trading = pd.read_csv(evaluation / "trading_summary.csv")
        add("winrate", rel(evaluation), lambda t: T.winrate_table(trading, t))
        # Komposisi sinyal beli/jual diambil dari daftar transaksi RR 1:1.
        trades = {
            name: pd.read_csv(evaluation / f"trades_{name.lower().replace('-', '_')}_rr1.csv")
            for name in trading["model"].unique()
        }
        add("komposisi_sinyal", rel(evaluation), lambda t: T.signal_composition(trades, t))

    # --- Ablasi ------------------------------------------------------------
    ablation = latest_run_dir(config.RESULTS_DIR, "ablation")
    if ablation is None:
        skipped.append("ablasi (jalankan make ablation)")
    else:
        # Metrik tiap kombinasi fitur.
        summary = pd.read_csv(ablation / "summary.csv")
        keys = list(wording.table("ablasi").entries["kolom"])
        add(
            "ablasi",
            rel(ablation),
            lambda t: T.select(summary, keys, t, percent=["val_da_t24", "test_da_t24"]),
        )
        # Perilaku prediksi tiap kombinasi di data uji.
        y_test, preds = {}, {}
        for row in summary.itertuples(index=False):
            dataset = config.PROCESSED_DIR / f"dataset_ablation_{row.kode}.npz"
            y_test[row.kode] = np.load(dataset)["y_test"]
            preds[row.kode] = np.load(config.ROOT_DIR / row.run_dir / "predictions.npz")[
                "y_pred_test"
            ]
        add(
            "ablasi_perilaku_prediksi",
            rel(ablation),
            lambda t: T.ablation_behavior(y_test, preds, t),
        )

    # Tulis semua tabel, lalu tampilkan daftarnya.
    out = config.RESULTS_DIR / "tables"
    for path in T.write_tables(made, out, wording.section("berkas_tabel")):
        print(f"    ✓ {path.relative_to(config.ROOT_DIR)}")
    print(f"    ✓ {(out / 'semua_tabel.md').relative_to(config.ROOT_DIR)} (format Indonesia)")
    for reason in skipped:
        print(f"    – dilewati: {reason}")


STAGE_FUNCS = {
    "fetch_data": stage_fetch_data,
    "build_features": stage_build_features,
    "train_baseline": stage_train_baseline,
    "optimize_pso": stage_optimize_pso,
    "optimize_de": stage_optimize_de,
    "screen_pso": stage_screen_pso,
    "screen_de": stage_screen_de,
    "confirm_pso": stage_confirm_pso,
    "confirm_de": stage_confirm_de,
    "evaluate": stage_evaluate,
    "segment": stage_segment,
    "ablation": stage_ablation,
    "horizon": stage_horizon,
    "window_search": stage_window_search,
    "window_diagnostic": stage_window_diagnostic,
    "figures": stage_figures,
    "tables": stage_tables,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # Argumen: --stage (tahap yang dijalankan) dan --rank (khusus konfirmasi).
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Pipeline prediksi XAU/USD jangka pendek dengan LSTM (PSO & DE).",
    )
    parser.add_argument(
        "--stage",
        required=True,
        choices=[*STAGES, "all"],
        help="Tahap pipeline yang dijalankan; 'all' menjalankan semuanya berurutan.",
    )
    parser.add_argument(
        "--rank",
        type=int,
        help="Peringkat hasil penyaringan untuk confirm_pso / confirm_de (1 = terbaik).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # 'all' = pipeline utama; tuning dua tahap dijalankan manual (lama, per kombinasi).
    pipeline = tuple(st for st in STAGES if not st.startswith(("screen_", "confirm_")))
    stages = pipeline if args.stage == "all" else (args.stage,)

    # Jalankan tahap satu per satu; tahap konfirmasi butuh peringkat kombinasinya.
    for name in stages:
        print(f"==> stage: {name}")
        if name.startswith("confirm_"):
            STAGE_FUNCS[name](rank=args.rank)
        else:
            STAGE_FUNCS[name]()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
