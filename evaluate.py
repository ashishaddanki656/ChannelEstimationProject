import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

from models.transformer_model import LearnedPositionEmbedding


RESULTS_DIR = os.environ.get("RESULTS_DIR", "results/evaluation")
os.makedirs(RESULTS_DIR, exist_ok=True)

DATASET_PATH = os.environ.get("DATASET_PATH", "dataset/H_filtered.npy")
BASELINE_MODEL_PATH = os.environ.get(
    "BASELINE_MODEL_PATH",
    "results/baseline/baseline_best_model.keras",
)
CNN_MODEL_PATH = os.environ.get(
    "CNN_MODEL_PATH",
    "results/cnn/baseline_best_model.keras",
)
RESIDUAL_MODEL_PATH = os.environ.get(
    "RESIDUAL_MODEL_PATH",
    "results/residual/baseline_best_model.keras",
)
DUAL_DOMAIN_MODEL_PATH = os.environ.get(
    "DUAL_DOMAIN_MODEL_PATH",
    "results/dual_domain_finetuned/dual_domain_best_model.keras",
)
TRANSFORMER_MODEL_PATH = os.environ.get(
    "TRANSFORMER_MODEL_PATH",
    "results/transformer_v2/final_model.keras",
)

SNR_LIST = [0, 5, 10, 15, 20, 25, 30]
SNR_MAX = 30.0
NUM_TEST_SAMPLES = int(os.environ.get("NUM_TEST_SAMPLES", 1000))
EVAL_BATCH_SIZE = int(os.environ.get("EVAL_BATCH_SIZE", 8))
EXAMPLE_SNR_LIST = [0, 15, 30]
SPLIT_RANDOM_STATE = int(os.environ.get("SPLIT_RANDOM_STATE", 42))
TEST_RANDOM_STATE = int(os.environ.get("TEST_RANDOM_STATE", 2026))
TEST_RATIO = float(os.environ.get("TEST_RATIO", 0.2))

PLOT_STYLE = {
    "LS": {"marker": "o", "color": "#4d4d4d", "linestyle": "--"},
    "Diag_Wiener": {"marker": "^", "color": "#ff7f0e", "linestyle": "-."},
    "CNN": {"marker": "v", "color": "#8c564b", "linestyle": "-"},
    "Residual_CNN": {"marker": "X", "color": "#e377c2", "linestyle": "-"},
    "Transformer": {"marker": "P", "color": "#9467bd", "linestyle": "-"},
    "Hybrid": {"marker": "s", "color": "#1f77b4", "linestyle": "-"},
    "Dual_Domain_Refiner": {"marker": "D", "color": "#2ca02c", "linestyle": "-"},
}


def nmse_np(y_true, y_pred):
    error_power = np.sum(np.square(y_true - y_pred), axis=(1, 2, 3))
    signal_power = np.sum(np.square(y_true), axis=(1, 2, 3))
    return np.mean(error_power / (signal_power + 1e-10))


def nmse_db_np(y_true, y_pred):
    return 10.0 * np.log10(nmse_np(y_true, y_pred) + 1e-10)


def nmse_db_samples(y_true, y_pred):
    error_power = np.sum(np.square(y_true - y_pred), axis=(1, 2, 3))
    signal_power = np.sum(np.square(y_true), axis=(1, 2, 3))
    return 10.0 * np.log10(error_power / (signal_power + 1e-10) + 1e-10)


def summarize_nmse(y_true, y_pred):
    samples = nmse_db_samples(y_true, y_pred)
    return {
        "mean_db": float(np.mean(samples)),
        "std_db": float(np.std(samples)),
        "ci95_db": float(1.96 * np.std(samples) / np.sqrt(len(samples))),
    }


def nmse_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    error = y_true - y_pred
    numerator = tf.reduce_mean(tf.reduce_sum(tf.square(error), axis=[1, 2, 3]))
    denominator = tf.reduce_mean(tf.reduce_sum(tf.square(y_true), axis=[1, 2, 3]))
    return numerator / (denominator + 1e-10)


def nmse_db(y_true, y_pred):
    return 10.0 * tf.math.log(nmse_loss(y_true, y_pred)) / tf.math.log(10.0)


def complex_nmse_loss(y_true_complex, y_pred_complex):
    error = y_true_complex - y_pred_complex
    numerator = tf.reduce_mean(tf.reduce_sum(tf.square(tf.abs(error)), axis=[1, 2]))
    denominator = tf.reduce_mean(tf.reduce_sum(tf.square(tf.abs(y_true_complex)), axis=[1, 2]))
    return numerator / (denominator + 1e-10)


def dual_domain_nmse_loss(y_true, y_pred):
    spatial_loss = nmse_loss(y_true, y_pred)
    y_true_complex = tf.complex(y_true[..., 0], y_true[..., 1])
    y_pred_complex = tf.complex(y_pred[..., 0], y_pred[..., 1])
    true_fft = tf.signal.fft2d(y_true_complex)
    pred_fft = tf.signal.fft2d(y_pred_complex)
    return spatial_loss + 0.15 * complex_nmse_loss(true_fft, pred_fft)


def add_noise_and_ls(h_sample, snr_db, rng):
    h_complex = h_sample[:, :, 0] + 1j * h_sample[:, :, 1]
    qpsk_symbols = np.array(
        [1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j],
        dtype=np.complex64,
    ) / np.sqrt(2)

    pilot = qpsk_symbols[rng.integers(0, 4, size=(64, 64))]
    snr_linear = 10 ** (snr_db / 10)
    noise_variance = 1 / snr_linear
    noise = np.sqrt(noise_variance / 2) * (
        rng.standard_normal((64, 64)) + 1j * rng.standard_normal((64, 64))
    )

    received = h_complex * pilot + noise
    h_ls = received / pilot
    return np.stack([np.real(h_ls), np.imag(h_ls)], axis=-1).astype(np.float32)


def estimate_channel_power(h_data, train_indices):
    train_channels = h_data[train_indices]
    power = np.mean(np.square(train_channels[..., 0]) + np.square(train_channels[..., 1]), axis=0)
    return power.astype(np.float32)


def diagonal_wiener_filter(x_ls, channel_power, snr_db):
    snr_linear = 10 ** (snr_db / 10)
    noise_variance = 1.0 / snr_linear
    gain = channel_power / (channel_power + noise_variance + 1e-10)
    return x_ls * gain[None, :, :, None]


def load_model_if_exists(path):
    if not os.path.exists(path):
        print(f"Skipping missing model: {path}")
        return None

    return load_model(
        path,
        compile=False,
        custom_objects={
            "nmse_loss": nmse_loss,
            "nmse_db": nmse_db,
            "dual_domain_nmse_loss": dual_domain_nmse_loss,
            "LearnedPositionEmbedding": LearnedPositionEmbedding,
            "ChannelEstimation>LearnedPositionEmbedding": LearnedPositionEmbedding,
        },
    )


def display_name(metric_key):
    return metric_key.replace("_NMSE_dB", "").replace("_", " ")


def save_plot(path_base):
    plt.savefig(f"{path_base}.png", dpi=400, bbox_inches="tight")
    plt.savefig(f"{path_base}.pdf", bbox_inches="tight")
    plt.close()


def save_nmse_plot(rows, fieldnames):
    plt.figure(figsize=(7.2, 4.8))
    for key in fieldnames:
        if key == "SNR_dB" or not key.endswith("_NMSE_dB"):
            continue

        name = display_name(key)
        style = PLOT_STYLE.get(name.replace(" ", "_"), {})
        plt.plot(
            [row["SNR_dB"] for row in rows],
            [row.get(key, np.nan) for row in rows],
            linewidth=2.2,
            markersize=6,
            label=name,
            **style,
        )

    plt.xlabel("SNR (dB)", fontsize=12)
    plt.ylabel("NMSE (dB)", fontsize=12)
    plt.title("NMSE Performance under Different SNR Conditions", fontsize=13)
    plt.grid(True, linestyle="--", linewidth=0.6, alpha=0.65)
    plt.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    save_plot(f"{RESULTS_DIR}/fig_nmse_vs_snr")


def save_markdown_table(rows, fieldnames):
    md_path = f"{RESULTS_DIR}/paper_nmse_table.md"
    with open(md_path, "w") as f:
        f.write("| " + " | ".join(fieldnames) + " |\n")
        f.write("| " + " | ".join(["---"] * len(fieldnames)) + " |\n")
        for row in rows:
            values = []
            for key in fieldnames:
                value = row.get(key, "")
                if isinstance(value, (float, np.floating)):
                    value = f"{value:.3f}"
                values.append(str(value))
            f.write("| " + " | ".join(values) + " |\n")


def save_latex_table(rows, fieldnames):
    tex_path = f"{RESULTS_DIR}/paper_nmse_table.tex"
    headers = [key.replace("_", " ") for key in fieldnames]
    with open(tex_path, "w") as f:
        f.write("\\begin{table}[t]\n")
        f.write("\\centering\n")
        f.write("\\caption{NMSE performance comparison under different SNR conditions.}\n")
        f.write("\\label{tab:nmse_snr}\n")
        f.write("\\begin{tabular}{" + "c" * len(fieldnames) + "}\n")
        f.write("\\hline\n")
        f.write(" & ".join(headers) + " \\\\\n")
        f.write("\\hline\n")
        for row in rows:
            values = []
            for key in fieldnames:
                value = row.get(key, "")
                if isinstance(value, (float, np.floating)):
                    value = f"{value:.3f}"
                values.append(str(value))
            f.write(" & ".join(values) + " \\\\\n")
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")


def save_complexity_report(models):
    rows = []
    for name, model in models.items():
        if model is None:
            continue
        rows.append(
            {
                "model": name,
                "parameters": int(model.count_params()),
                "input_shape": str(model.input_shape),
                "output_shape": str(model.output_shape),
            }
        )

    with open(f"{RESULTS_DIR}/model_complexity.json", "w") as f:
        json.dump(rows, f, indent=2)

    with open(f"{RESULTS_DIR}/model_complexity.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "parameters", "input_shape", "output_shape"])
        writer.writeheader()
        writer.writerows(rows)


def save_example_figure(snr_db, y_true, x_ls, predictions):
    panels = [("Ground Truth", y_true), ("LS Estimate", x_ls)]
    for name, pred in predictions.items():
        panels.append((name.replace("_", " "), pred))

    cols = len(panels)
    plt.figure(figsize=(3.1 * cols, 3.0))
    values = [np.sqrt(np.square(panel[..., 0]) + np.square(panel[..., 1])) for _, panel in panels]
    vmin = min(float(np.min(value)) for value in values)
    vmax = max(float(np.percentile(value, 99)) for value in values)

    for i, (title, panel) in enumerate(panels, start=1):
        magnitude = np.sqrt(np.square(panel[..., 0]) + np.square(panel[..., 1]))
        ax = plt.subplot(1, cols, i)
        image = ax.imshow(magnitude, cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle(f"Example Channel Magnitude Reconstruction at {snr_db} dB", fontsize=12)
    plt.colorbar(image, ax=plt.gcf().axes, fraction=0.025, pad=0.02)
    save_plot(f"{RESULTS_DIR}/fig_example_reconstruction_{snr_db}db")


def save_evaluation_metadata(h_data, test_indices):
    metadata = {
        "dataset_path": DATASET_PATH,
        "dataset_shape": list(h_data.shape),
        "num_test_samples": int(len(test_indices)),
        "test_ratio": TEST_RATIO,
        "split_random_state": SPLIT_RANDOM_STATE,
        "test_random_state": TEST_RANDOM_STATE,
        "snr_list_db": SNR_LIST,
        "snr_max_for_conditioning": SNR_MAX,
        "pilot_modulation": "QPSK",
        "noise_model": "AWGN",
        "metric": "NMSE in dB",
        "classical_baseline": "Diagonal Wiener shrinkage estimator using per-resource-element channel power estimated from the training split.",
        "deep_model_note": "Five deep estimators are compared: CNN, Residual CNN, Transformer, Hybrid, and Dual-Domain Refiner.",
        "cnn_model_path": CNN_MODEL_PATH,
        "residual_model_path": RESIDUAL_MODEL_PATH,
        "hybrid_model_path": BASELINE_MODEL_PATH,
        "transformer_model_path": TRANSFORMER_MODEL_PATH,
        "dual_domain_model_path": DUAL_DOMAIN_MODEL_PATH,
    }
    with open(f"{RESULTS_DIR}/evaluation_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)


def main():
    h_data = np.load(DATASET_PATH)
    all_indices = np.arange(len(h_data))
    split_rng = np.random.default_rng(SPLIT_RANDOM_STATE)
    split_rng.shuffle(all_indices)
    test_size = max(1, int(len(all_indices) * TEST_RATIO))
    test_pool = all_indices[:test_size]
    train_indices = all_indices[test_size:]

    rng = np.random.default_rng(TEST_RANDOM_STATE)
    test_indices = rng.choice(test_pool, size=min(NUM_TEST_SAMPLES, len(test_pool)), replace=False)
    channel_power = estimate_channel_power(h_data, train_indices)

    models = {
        "CNN": load_model_if_exists(CNN_MODEL_PATH),
        "Residual_CNN": load_model_if_exists(RESIDUAL_MODEL_PATH),
        "Transformer": load_model_if_exists(TRANSFORMER_MODEL_PATH),
        "Hybrid": load_model_if_exists(BASELINE_MODEL_PATH),
        "Dual_Domain_Refiner": load_model_if_exists(DUAL_DOMAIN_MODEL_PATH),
    }
    save_complexity_report(models)
    save_evaluation_metadata(h_data, test_indices)

    rows = []
    for snr_db in SNR_LIST:
        x_test = np.zeros((len(test_indices), 64, 64, 2), dtype=np.float32)
        y_test = np.zeros((len(test_indices), 64, 64, 2), dtype=np.float32)

        snr_rng = np.random.default_rng(1000 + snr_db)
        for i, idx in enumerate(test_indices):
            y_test[i] = h_data[idx]
            x_test[i] = add_noise_and_ls(h_data[idx], snr_db, snr_rng)

        wiener_prediction = diagonal_wiener_filter(x_test, channel_power, snr_db)
        row = {
            "SNR_dB": snr_db,
            "LS_NMSE_dB": nmse_db_np(y_test, x_test),
            "LS_CI95_dB": summarize_nmse(y_test, x_test)["ci95_db"],
            "Diag_Wiener_NMSE_dB": nmse_db_np(y_test, wiener_prediction),
            "Diag_Wiener_CI95_dB": summarize_nmse(y_test, wiener_prediction)["ci95_db"],
        }
        sample_predictions = {}
        if snr_db in EXAMPLE_SNR_LIST:
            sample_predictions["Diag_Wiener"] = wiener_prediction[0]

        for name, model in models.items():
            if model is None:
                continue

            prediction = model.predict(x_test, batch_size=EVAL_BATCH_SIZE, verbose=0)

            row[f"{name}_NMSE_dB"] = nmse_db_np(y_test, prediction)
            row[f"{name}_CI95_dB"] = summarize_nmse(y_test, prediction)["ci95_db"]
            if snr_db in EXAMPLE_SNR_LIST:
                sample_predictions[name] = prediction[0]

        rows.append(row)
        if snr_db in EXAMPLE_SNR_LIST:
            save_example_figure(snr_db, y_test[0], x_test[0], sample_predictions)
        print(row)

    fieldnames = sorted({key for row in rows for key in row.keys()})
    fieldnames.remove("SNR_dB")
    fieldnames = ["SNR_dB"] + fieldnames

    csv_path = f"{RESULTS_DIR}/nmse_vs_snr.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    save_nmse_plot(rows, fieldnames)
    save_markdown_table(rows, fieldnames)
    save_latex_table(rows, fieldnames)

    print(f"\nSaved evaluation CSV: {csv_path}")
    print(f"Saved paper plots/tables in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
