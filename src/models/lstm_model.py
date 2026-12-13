"""Bab 3.5 — Model LSTM: Input -> LSTM(units) -> Dropout -> Dense(24).

Arsitektur sama untuk baseline, LSTM-PSO, dan LSTM-DE; yang berbeda hanya
units, dropout, dan learning rate.
"""

from __future__ import annotations

import keras
import tensorflow as tf

from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_device() -> str:
    """Nama GPU yang dipakai TensorFlow (mis. 'Tesla T4'), atau 'CPU'."""
    # Cek apakah TensorFlow menemukan GPU; bila tidak, pelatihan memakai CPU.
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        return "CPU"
    return tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, dan backend Keras sekaligus — run ulang = hasil sama."""
    keras.utils.set_random_seed(seed)
    if compute_device() != "CPU":
        # cuDNN tidak deterministik secara bawaan; di CPU hasil sudah identik antar run.
        tf.config.experimental.enable_op_determinism()


def build_lstm_model(
    input_shape: tuple[int, int],
    output_length: int,
    units: int,
    dropout: float,
    learning_rate: float,
) -> keras.Model:
    """Bangun & compile LSTM satu lapis dengan loss MSE dan optimizer Adam."""
    # Tolak hyperparameter yang tidak masuk akal.
    if units < 1:
        raise ValueError("units harus >= 1")
    if not 0.0 <= dropout < 1.0:
        raise ValueError("dropout harus di [0, 1)")

    # Susun lapisan: input -> LSTM -> Dropout -> Dense (satu neuron per jam prediksi).
    model = keras.Sequential(
        [
            keras.Input(shape=input_shape),
            keras.layers.LSTM(int(units)),
            keras.layers.Dropout(dropout),
            keras.layers.Dense(output_length),
        ],
        name="lstm",
    )
    # Tentukan optimizer Adam, loss MSE, dan metrik RMSE.
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=[keras.metrics.RootMeanSquaredError(name="rmse")],
    )
    return model


def train_model(
    model: keras.Model,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs: int,
    batch_size: int,
    patience: int,
    verbose: int = 2,
) -> keras.callbacks.History:
    """Latih dengan early stopping pada val_loss; bobot epoch terbaik dipulihkan.

    shuffle=True hanya mengacak urutan jendela antar batch, isi jendela tetap berurutan.
    """
    # Hentikan bila val_loss tidak membaik selama `patience` epoch, lalu pakai bobot terbaik.
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True
    )
    # Latih model; data validasi hanya dipakai untuk memantau, tidak ikut dipelajari.
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        callbacks=[early_stop],
        verbose=verbose,
    )
    # Cari epoch dengan val_loss terkecil untuk dicatat di log.
    best = min(range(len(history.history["val_loss"])), key=history.history["val_loss"].__getitem__)
    logger.info(
        "Selesai %d epoch; terbaik epoch %d (val_loss=%.3e)",
        len(history.history["val_loss"]),
        best + 1,
        history.history["val_loss"][best],
    )
    return history
