import os
import time

import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

from models.transformer_model import LearnedPositionEmbedding


MODEL_PATHS = {
    "CNN": os.environ.get("CNN_MODEL_PATH", "results/cnn/baseline_best_model.keras"),
    "Residual CNN": os.environ.get(
        "RESIDUAL_MODEL_PATH",
        "results/residual/baseline_best_model.keras",
    ),
    "Transformer": os.environ.get(
        "TRANSFORMER_MODEL_PATH",
        "results/transformer_v2/final_model.keras",
    ),
    "Hybrid": os.environ.get(
        "BASELINE_MODEL_PATH",
        "results/baseline/baseline_best_model.keras",
    ),
    "Dual-Domain Refiner": os.environ.get(
        "DUAL_DOMAIN_MODEL_PATH",
        "results/dual_domain_finetuned/dual_domain_best_model.keras",
    ),
}

NUM_WARMUP_RUNS = int(os.environ.get("NUM_WARMUP_RUNS", 10))
NUM_TIMED_RUNS = int(os.environ.get("NUM_TIMED_RUNS", 100))
OUTPUT_PATH = os.environ.get("INFERENCE_TIME_OUTPUT", "results/inference_time.csv")
TABLE_OUTPUT_DIR = os.environ.get("TABLE_OUTPUT_DIR", "results/evaluation_5models_200")

CUSTOM_OBJECTS = {
    "LearnedPositionEmbedding": LearnedPositionEmbedding,
    "ChannelEstimation>LearnedPositionEmbedding": LearnedPositionEmbedding,
}


def model_input(model, dummy_channel, dummy_snr):
    if isinstance(model.input_shape, list) and len(model.input_shape) > 1:
        return [dummy_channel, dummy_snr]
    return dummy_channel


def save_markdown_table(path, headers, rows):
    with open(path, "w") as f:
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for row in rows:
            f.write("| " + " | ".join(row) + " |\n")


def save_latex_table(path, caption, label, headers, rows):
    with open(path, "w") as f:
        f.write("\\begin{table}[t]\n")
        f.write("\\centering\n")
        f.write(f"\\caption{{{caption}}}\n")
        f.write(f"\\label{{{label}}}\n")
        f.write("\\begin{tabular}{" + "l" + "r" * (len(headers) - 1) + "}\n")
        f.write("\\hline\n")
        f.write(" & ".join(headers) + " \\\\\n")
        f.write("\\hline\n")
        for row in rows:
            f.write(" & ".join(row) + " \\\\\n")
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")


def save_paper_tables(rows):
    os.makedirs(TABLE_OUTPUT_DIR, exist_ok=True)

    inference_rows = [
        [row["Model"], f"{row['Inference_ms']:.3f}"]
        for row in rows
    ]
    parameter_rows = [
        [row["Model"], f"{row['Parameters']:,}"]
        for row in rows
    ]

    save_markdown_table(
        os.path.join(TABLE_OUTPUT_DIR, "paper_inference_time_table.md"),
        ["Model", "Inference Time (ms/sample)"],
        inference_rows,
    )
    save_latex_table(
        os.path.join(TABLE_OUTPUT_DIR, "paper_inference_time_table.tex"),
        "Average inference time per channel sample.",
        "tab:inference_time",
        ["Model", "Inference Time (ms/sample)"],
        inference_rows,
    )

    save_markdown_table(
        os.path.join(TABLE_OUTPUT_DIR, "paper_parameter_count_table.md"),
        ["Model", "Parameters"],
        parameter_rows,
    )
    save_latex_table(
        os.path.join(TABLE_OUTPUT_DIR, "paper_parameter_count_table.tex"),
        "Trainable parameter count of the compared deep estimators.",
        "tab:parameter_count",
        ["Model", "Parameters"],
        parameter_rows,
    )


def main():
    dummy_channel = np.random.randn(1, 64, 64, 2).astype(np.float32)
    dummy_snr = np.array([[20]], dtype=np.float32)

    rows = []
    for name, path in MODEL_PATHS.items():
        if not os.path.exists(path):
            print(f"Skipping missing model: {name} -> {path}")
            continue

        model = load_model(path, compile=False, custom_objects=CUSTOM_OBJECTS)
        inputs = model_input(model, dummy_channel, dummy_snr)

        for _ in range(NUM_WARMUP_RUNS):
            model.predict(inputs, verbose=0)

        start = time.perf_counter()
        for _ in range(NUM_TIMED_RUNS):
            model.predict(inputs, verbose=0)
        end = time.perf_counter()

        average_ms = ((end - start) / NUM_TIMED_RUNS) * 1000.0
        params = model.count_params()
        rows.append(
            {
                "Model": name,
                "Parameters": params,
                "Inference_ms": round(average_ms, 3),
            }
        )
        print(f"{name}: {average_ms:.3f} ms, {params} params")

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT_PATH, index=False)
    save_paper_tables(rows)
    print(f"\nSaved inference time CSV: {OUTPUT_PATH}")
    print(f"Saved paper tables in: {TABLE_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
