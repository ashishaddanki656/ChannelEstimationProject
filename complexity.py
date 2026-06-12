from tensorflow.keras.models import load_model
import pandas as pd

from models.transformer_model import LearnedPositionEmbedding

models = {

    "CNN":
    r"results\cnn\baseline_best_model.keras",

    "Residual CNN":
    r"results\residual\baseline_best_model.keras",

    "Transformer":
    r"results\transformer_v2\final_model.keras",

    "Hybrid":
    r"results\baseline\baseline_best_model.keras",

    "Dual-Domain Refiner":
    r"results\dual_domain_finetuned\dual_domain_best_model.keras"
}

results = []

for name, path in models.items():

    try:

        model = load_model(
            path,
            compile=False,
            custom_objects={
                "LearnedPositionEmbedding": LearnedPositionEmbedding,
                "ChannelEstimation>LearnedPositionEmbedding": LearnedPositionEmbedding,
            },
        )

        params = model.count_params()

        results.append([
            name,
            params
        ])

        print(
            name,
            params
        )

    except Exception as e:

        print(
            f"Could not load {name}: {e}"
        )

df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Parameters"
    ]
)

df.to_csv(
    "results/model_complexity.csv",
    index=False
)

print("\nSaved model_complexity.csv")
