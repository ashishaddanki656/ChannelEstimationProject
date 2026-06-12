import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam

from models.dual_domain_refiner import build_dual_domain_refiner


SEED = int(os.environ.get("SEED", 42))
np.random.seed(SEED)
tf.random.set_seed(SEED)

SAVE_DIR = os.environ.get("SAVE_DIR", "results/dual_domain_finetuned")
BASELINE_MODEL_PATH = os.environ.get(
    "BASELINE_MODEL_PATH",
    "results/baseline/baseline_best_model.keras",
)
BEST_MODEL_PATH = f"{SAVE_DIR}/dual_domain_best_model.keras"
FINAL_MODEL_PATH = f"{SAVE_DIR}/final_model.keras"

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 4))
WARMUP_EPOCHS = int(os.environ.get("WARMUP_EPOCHS", 3))
EPOCHS = int(os.environ.get("EPOCHS", 20))
STEPS_PER_EPOCH = int(os.environ.get("STEPS_PER_EPOCH", 300))
VALIDATION_STEPS = int(os.environ.get("VALIDATION_STEPS", 50))
DUAL_DOMAIN_ALPHA = float(os.environ.get("DUAL_DOMAIN_ALPHA", 0.15))
BASE_LR = float(os.environ.get("BASE_LR", 1e-5))
HEAD_LR = float(os.environ.get("HEAD_LR", 1e-4))
TRAIN_BASE = os.environ.get("TRAIN_BASE", "1") == "1"

SNR_LIST = [0, 5, 10, 15, 20, 25, 30]
QPSK_SYMBOLS = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]) / np.sqrt(2)


def nmse_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    error = y_true - y_pred
    numerator = tf.reduce_mean(tf.reduce_sum(tf.square(error), axis=[1, 2, 3]))
    denominator = tf.reduce_mean(tf.reduce_sum(tf.square(y_true), axis=[1, 2, 3]))
    return numerator / (denominator + 1e-10)


def nmse_db(y_true, y_pred):
    return 10.0 * tf.math.log(nmse_loss(y_true, y_pred) + 1e-10) / tf.math.log(10.0)


def complex_nmse_loss(y_true_complex, y_pred_complex):
    error = y_true_complex - y_pred_complex
    numerator = tf.reduce_mean(tf.reduce_sum(tf.square(tf.abs(error)), axis=[1, 2]))
    denominator = tf.reduce_mean(tf.reduce_sum(tf.square(tf.abs(y_true_complex)), axis=[1, 2]))
    return numerator / (denominator + 1e-10)


def dual_domain_nmse_loss(y_true, y_pred):
    spatial_loss = nmse_loss(y_true, y_pred)

    y_true_complex = tf.complex(y_true[..., 0], y_true[..., 1])
    y_pred_complex = tf.complex(y_pred[..., 0], y_pred[..., 1])
    true_spectrum = tf.signal.fft2d(y_true_complex)
    pred_spectrum = tf.signal.fft2d(y_pred_complex)
    spectral_loss = complex_nmse_loss(true_spectrum, pred_spectrum)

    return spatial_loss + DUAL_DOMAIN_ALPHA * spectral_loss


def make_noisy_ls_sample(h_sample):
    h_complex = h_sample[:, :, 0] + 1j * h_sample[:, :, 1]
    pilot = QPSK_SYMBOLS[np.random.randint(0, 4, size=(64, 64))]
    snr_db = np.random.choice(SNR_LIST)
    snr_linear = 10 ** (snr_db / 10)
    noise_variance = 1 / snr_linear
    noise = np.sqrt(noise_variance / 2) * (
        np.random.randn(64, 64) + 1j * np.random.randn(64, 64)
    )

    received = h_complex * pilot + noise
    h_ls = received / pilot
    return np.stack([np.real(h_ls), np.imag(h_ls)], axis=-1).astype(np.float32)


def data_generator(h_data, indices, training=True):
    while True:
        if training:
            np.random.shuffle(indices)

        for start in range(0, len(indices), BATCH_SIZE):
            batch_ids = indices[start:start + BATCH_SIZE]
            x_batch = np.zeros((len(batch_ids), 64, 64, 2), dtype=np.float32)
            y_batch = np.zeros((len(batch_ids), 64, 64, 2), dtype=np.float32)

            for i, idx in enumerate(batch_ids):
                y_batch[i] = h_data[idx]
                x_batch[i] = make_noisy_ls_sample(h_data[idx])

            yield x_batch, y_batch


def make_dataset(h_data, indices, training):
    dataset = tf.data.Dataset.from_generator(
        lambda: data_generator(h_data, indices, training=training),
        output_signature=(
            tf.TensorSpec(shape=(None, 64, 64, 2), dtype=tf.float32),
            tf.TensorSpec(shape=(None, 64, 64, 2), dtype=tf.float32),
        ),
    )
    return dataset.prefetch(tf.data.AUTOTUNE)


def compile_model(model, learning_rate):
    model.compile(
        optimizer=Adam(learning_rate=learning_rate, clipnorm=1.0),
        loss=dual_domain_nmse_loss,
        metrics=[nmse_db],
    )


def train_phase(model, train_ds, val_ds, epochs, learning_rate, callbacks):
    if epochs <= 0:
        return None

    compile_model(model, learning_rate)
    return model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        steps_per_epoch=STEPS_PER_EPOCH,
        validation_steps=VALIDATION_STEPS,
        callbacks=callbacks,
        verbose=1,
    )


def set_nested_baseline_trainable(model, trainable):
    nested_models = [layer for layer in model.layers if isinstance(layer, Model)]
    if not nested_models:
        raise ValueError("Could not find the nested baseline model inside the refiner.")

    nested_models[0].trainable = trainable


def merge_histories(*histories):
    merged = {}
    for history in histories:
        if history is None:
            continue
        for key, values in history.history.items():
            merged.setdefault(key, []).extend(values)
    return merged


def plot_history(history):
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.get("loss", []), label="Train Loss")
    plt.plot(history.get("val_loss", []), label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Dual-Domain Loss")
    plt.title("Dual-Domain Fine-Tuning Loss")
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.get("nmse_db", []), label="Train NMSE")
    plt.plot(history.get("val_nmse_db", []), label="Validation NMSE")
    plt.xlabel("Epoch")
    plt.ylabel("NMSE (dB)")
    plt.title("NMSE vs Epoch")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/training_curves.png", dpi=300)
    plt.close()


def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    if not os.path.exists(BASELINE_MODEL_PATH):
        raise FileNotFoundError(
            f"Baseline checkpoint not found: {BASELINE_MODEL_PATH}. "
            "Train train_baseline.py first or set BASELINE_MODEL_PATH."
        )

    h_data = np.load("dataset/H_filtered.npy")
    print("Dataset Shape:", h_data.shape)

    indices = np.arange(len(h_data))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=42,
        shuffle=True,
    )
    print("Train Samples:", len(train_idx))
    print("Validation Samples:", len(val_idx))

    train_ds = make_dataset(h_data, train_idx, training=True)
    val_ds = make_dataset(h_data, val_idx, training=False)

    if os.path.exists(BEST_MODEL_PATH):
        print(f"\nResuming fine-tuned model: {BEST_MODEL_PATH}\n")
        model = load_model(
            BEST_MODEL_PATH,
            custom_objects={
                "nmse_loss": nmse_loss,
                "nmse_db": nmse_db,
                "dual_domain_nmse_loss": dual_domain_nmse_loss,
            },
        )
    else:
        print(f"\nLoading baseline checkpoint: {BASELINE_MODEL_PATH}\n")
        baseline = load_model(
            BASELINE_MODEL_PATH,
            compile=False,
            custom_objects={"nmse_loss": nmse_loss, "nmse_db": nmse_db},
        )
        model = build_dual_domain_refiner(baseline, train_base=False)

    model.summary()

    callbacks = [
        ModelCheckpoint(
            filepath=BEST_MODEL_PATH,
            monitor="val_nmse_db",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_nmse_db",
            mode="min",
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_nmse_db",
            mode="min",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        CSVLogger(f"{SAVE_DIR}/training_log.csv", append=os.path.exists(f"{SAVE_DIR}/training_log.csv")),
    ]

    print("\nWarmup: training only the new refinement head.\n")
    set_nested_baseline_trainable(model, False)
    warmup_history = train_phase(
        model,
        train_ds,
        val_ds,
        WARMUP_EPOCHS,
        HEAD_LR,
        callbacks,
    )

    if TRAIN_BASE:
        print("\nFine-tuning: unfreezing baseline with a smaller learning rate.\n")
        set_nested_baseline_trainable(model, True)
    else:
        print("\nFine-tuning: keeping baseline frozen; set TRAIN_BASE=1 to unfreeze it.\n")

    finetune_history = train_phase(
        model,
        train_ds,
        val_ds,
        EPOCHS,
        BASE_LR if TRAIN_BASE else HEAD_LR,
        callbacks,
    )

    best_model = load_model(
        BEST_MODEL_PATH,
        custom_objects={
            "nmse_loss": nmse_loss,
            "nmse_db": nmse_db,
            "dual_domain_nmse_loss": dual_domain_nmse_loss,
        },
    )
    best_model.save(FINAL_MODEL_PATH)
    print(f"\nBest validation model saved as: {FINAL_MODEL_PATH}")

    history = merge_histories(warmup_history, finetune_history)
    with open(f"{SAVE_DIR}/training_history.json", "w") as f:
        json.dump(history, f)
    plot_history(history)

    metadata = {
        "baseline_model_path": BASELINE_MODEL_PATH,
        "best_model_path": BEST_MODEL_PATH,
        "final_model_path": FINAL_MODEL_PATH,
        "loss": "spatial_nmse + alpha * fft2d_nmse",
        "dual_domain_alpha": DUAL_DOMAIN_ALPHA,
        "warmup_epochs": WARMUP_EPOCHS,
        "finetune_epochs": EPOCHS,
        "train_base": TRAIN_BASE,
        "snr_list": SNR_LIST,
        "seed": SEED,
    }
    with open(f"{SAVE_DIR}/training_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nTraining Completed Successfully!")
    print("\nSaved Files:")
    print("- dual_domain_best_model.keras")
    print("- final_model.keras")
    print("- training_log.csv")
    print("- training_history.json")
    print("- training_metadata.json")
    print("- training_curves.png")


if __name__ == "__main__":
    main()
