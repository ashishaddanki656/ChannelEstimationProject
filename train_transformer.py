import os
import json
import numpy as np
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from tensorflow.keras.optimizers import Adam

from tensorflow.keras.callbacks import (

    ModelCheckpoint,
    ReduceLROnPlateau,
    EarlyStopping,
    CSVLogger
)

from tensorflow.keras.models import load_model

# =========================================================
# IMPORT MODEL
# =========================================================

from models.transformer_model import build_transformer_model


SEED = int(os.environ.get("SEED", 42))
np.random.seed(SEED)
tf.random.set_seed(SEED)

# =========================================================
# NMSE LOSS
# =========================================================

def nmse_loss(y_true, y_pred):

    y_true = tf.cast(y_true, tf.float32)

    y_pred = tf.cast(y_pred, tf.float32)

    error = y_true - y_pred

    numerator = tf.reduce_mean(

        tf.reduce_sum(

            tf.square(error),

            axis=[1,2,3]
        )
    )

    denominator = tf.reduce_mean(

        tf.reduce_sum(

            tf.square(y_true),

            axis=[1,2,3]
        )
    )

    return numerator / (denominator + 1e-10)

# =========================================================
# NMSE dB
# =========================================================

def nmse_db(y_true, y_pred):

    return 10.0 * tf.math.log(

        nmse_loss(y_true, y_pred)

    ) / tf.math.log(10.0)

# =========================================================
# CREATE SAVE DIRECTORY
# =========================================================

SAVE_DIR = os.environ.get("SAVE_DIR", "results/transformer")

os.makedirs(SAVE_DIR, exist_ok=True)

# =========================================================
# LOAD DATASET
# =========================================================

H_data = np.load("dataset/H_filtered.npy")

print("Dataset Shape:", H_data.shape)

# =========================================================
# TRAIN / VALIDATION SPLIT
# =========================================================

indices = np.arange(len(H_data))

train_idx, val_idx = train_test_split(

    indices,

    test_size=0.2,

    random_state=42,

    shuffle=True
)

print("Train Samples:", len(train_idx))

print("Validation Samples:", len(val_idx))

# =========================================================
# QPSK PILOTS
# =========================================================

qam_symbols = np.array([

    1+1j,
    1-1j,
    -1+1j,
    -1-1j

]) / np.sqrt(2)

# =========================================================
# TRAINING SETTINGS
# =========================================================

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 2))

EPOCHS = int(os.environ.get("EPOCHS", 10))

SNR_LIST = [0,5,10,15,20,25,30]

STEPS_PER_EPOCH = int(os.environ.get("STEPS_PER_EPOCH", 100))
VALIDATION_STEPS = int(os.environ.get("VALIDATION_STEPS",20))

# =========================================================
# DATA GENERATOR
# =========================================================

def data_generator(indices, training=True):

    while True:

        if training:

            np.random.shuffle(indices)

        for start in range(

            0,

            len(indices),

            BATCH_SIZE
        ):

            batch_ids = indices[

                start:start+BATCH_SIZE
            ]

            current_batch_size = len(batch_ids)

            X_batch = np.zeros(

                (current_batch_size,64,64,2),

                dtype=np.float32
            )

            Y_batch = np.zeros(

                (current_batch_size,64,64,2),

                dtype=np.float32
            )

            for i, idx in enumerate(batch_ids):

                h_sample = H_data[idx]

                # =================================================
                # COMPLEX CHANNEL
                # =================================================

                H_complex = (

                    h_sample[:,:,0]

                    + 1j * h_sample[:,:,1]
                )

                # =================================================
                # RANDOM PILOTS
                # =================================================

                X_pilot = qam_symbols[

                    np.random.randint(

                        0,
                        4,
                        size=(64,64)
                    )
                ]

                # =================================================
                # RANDOM SNR
                # =================================================

                snr_db = np.random.choice(SNR_LIST)

                snr_linear = 10 ** (snr_db / 10)

                noise_variance = 1 / snr_linear

                # =================================================
                # AWGN NOISE
                # =================================================

                noise = np.sqrt(

                    noise_variance / 2

                ) * (

                    np.random.randn(64,64)

                    + 1j * np.random.randn(64,64)
                )

                # =================================================
                # RECEIVED SIGNAL
                # =================================================

                Y = (

                    H_complex * X_pilot

                    + noise
                )

                # =================================================
                # LS ESTIMATION
                # =================================================

                H_ls = Y / X_pilot

                # =================================================
                # INPUT
                # =================================================

                X_batch[i] = np.stack([

                    np.real(H_ls),

                    np.imag(H_ls)

                ], axis=-1)

                # =================================================
                # TARGET
                # =================================================

                Y_batch[i] = h_sample

            yield X_batch, Y_batch

# =========================================================
# TF DATASETS
# =========================================================

train_ds = tf.data.Dataset.from_generator(

    lambda: data_generator(

        train_idx,

        training=True
    ),

    output_signature=(

        tf.TensorSpec(

            shape=(None,64,64,2),

            dtype=tf.float32
        ),

        tf.TensorSpec(

            shape=(None,64,64,2),

            dtype=tf.float32
        )
    )
)

val_ds = tf.data.Dataset.from_generator(

    lambda: data_generator(

        val_idx,

        training=False
    ),

    output_signature=(

        tf.TensorSpec(

            shape=(None,64,64,2),

            dtype=tf.float32
        ),

        tf.TensorSpec(

            shape=(None,64,64,2),

            dtype=tf.float32
        )
    )
)

# =========================================================
# PREFETCH
# =========================================================

train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

# =========================================================
# LOAD SAVED MODEL OR BUILD NEW
# =========================================================

MODEL_PATH = f"{SAVE_DIR}/transformer_best_model.keras"
RESUME_TRAINING = os.environ.get("RESUME_TRAINING", "0") == "1"

if RESUME_TRAINING and os.path.exists(MODEL_PATH):

    print("\nLoading Saved Model...\n")

    model = load_model(

        MODEL_PATH,

        custom_objects={

            'nmse_loss': nmse_loss,

            'nmse_db': nmse_db
        }
    )

    print("Saved Model Loaded Successfully!")

else:

    print("\nBuilding New Model...\n")

    model = build_transformer_model()

# =========================================================
# MODEL SUMMARY
# =========================================================

model.summary()

# =========================================================
# COMPILE MODEL
# =========================================================

model.compile(

    optimizer=Adam(

        learning_rate=1e-4,

        clipnorm=1.0
    ),

    loss=nmse_loss,

    metrics=[nmse_db]
)

# =========================================================
# CALLBACKS
# =========================================================

callbacks = [

    ModelCheckpoint(

        filepath=MODEL_PATH,

        monitor='val_nmse_db',

        mode='min',

        save_best_only=True,

        verbose=1
    ),

    ReduceLROnPlateau(

        monitor='val_nmse_db',

        mode='min',

        factor=0.5,

        patience=5,

        min_lr=1e-6,

        verbose=1
    ),

    EarlyStopping(

        monitor='val_nmse_db',

        mode='min',

        patience=10,

        restore_best_weights=True,

        verbose=1
    ),

    CSVLogger(

        f"{SAVE_DIR}/training_log.csv"
    )
]

# =========================================================
# TRAIN MODEL
# =========================================================

history = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS,

    steps_per_epoch=STEPS_PER_EPOCH,

    validation_steps=VALIDATION_STEPS,

    callbacks=callbacks,

    verbose=1
)

# =========================================================
# SAVE FINAL MODEL
# =========================================================

model.save(

    f"{SAVE_DIR}/final_model.keras"
)

print("\nFinal Model Saved!")

# =========================================================
# SAVE TRAINING HISTORY
# =========================================================

with open(

    f"{SAVE_DIR}/training_history.json",

    "w"
) as f:

    json.dump(history.history, f)

print("Training History Saved!")

# =========================================================
# PLOT TRAINING CURVES
# =========================================================

plt.figure(figsize=(12,5))

# =========================================================
# LOSS
# =========================================================

plt.subplot(1,2,1)

plt.plot(

    history.history['loss'],

    label='Train Loss'
)

plt.plot(

    history.history['val_loss'],

    label='Validation Loss'
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title("NMSE Loss")

plt.grid(True)

plt.legend()

# =========================================================
# NMSE
# =========================================================

plt.subplot(1,2,2)

plt.plot(

    history.history['nmse_db'],

    label='Train NMSE'
)

plt.plot(

    history.history['val_nmse_db'],

    label='Validation NMSE'
)

plt.xlabel("Epoch")

plt.ylabel("NMSE (dB)")

plt.title("NMSE vs Epoch")

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig(

    f"{SAVE_DIR}/training_curves.png",

    dpi=300
)

print("\nTraining Completed Successfully!")

print("\nSaved Files:")

print("- transformer_best_model.keras")
print("- final_model.keras")
print("- training_log.csv")
print("- training_history.json")
print("- training_curves.png")
