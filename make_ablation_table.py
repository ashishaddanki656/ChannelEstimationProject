import csv
import os


RESULTS_DIR = os.environ.get("RESULTS_DIR", "results/evaluation_5models_200")
INPUT_CSV = os.environ.get("NMSE_CSV", os.path.join(RESULTS_DIR, "nmse_vs_snr.csv"))
TARGET_SNR_DB = int(os.environ.get("ABLATION_SNR_DB", 30))

VARIANTS = [
    ("CNN", "CNN_NMSE_dB"),
    ("Residual CNN", "Residual_CNN_NMSE_dB"),
    ("Transformer", "Transformer_NMSE_dB"),
    ("Hybrid", "Hybrid_NMSE_dB"),
    ("Dual-Domain Refiner", "Dual_Domain_Refiner_NMSE_dB"),
]


def read_target_row():
    with open(INPUT_CSV, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(float(row["SNR_dB"])) == TARGET_SNR_DB:
                return row
    raise ValueError(f"SNR {TARGET_SNR_DB} dB not found in {INPUT_CSV}")


def save_markdown(rows):
    path = os.path.join(RESULTS_DIR, "paper_ablation_30db_table.md")
    with open(path, "w") as f:
        f.write("| Model Variant | NMSE @ 30 dB |\n")
        f.write("| --- | --- |\n")
        for name, value in rows:
            f.write(f"| {name} | {value:.2f} |\n")
    return path


def save_latex(rows):
    path = os.path.join(RESULTS_DIR, "paper_ablation_30db_table.tex")
    with open(path, "w") as f:
        f.write("\\begin{table}[t]\n")
        f.write("\\centering\n")
        f.write("\\caption{Ablation comparison at 30 dB SNR.}\n")
        f.write("\\label{tab:ablation_30db}\n")
        f.write("\\begin{tabular}{lr}\n")
        f.write("\\hline\n")
        f.write("Model Variant & NMSE @ 30 dB \\\\\n")
        f.write("\\hline\n")
        for name, value in rows:
            f.write(f"{name} & {value:.2f} \\\\\n")
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    return path


def main():
    row = read_target_row()
    table_rows = [(name, float(row[column])) for name, column in VARIANTS]

    md_path = save_markdown(table_rows)
    tex_path = save_latex(table_rows)

    for name, value in table_rows:
        print(f"{name}: {value:.2f}")
    print(f"\nSaved: {md_path}")
    print(f"Saved: {tex_path}")


if __name__ == "__main__":
    main()
