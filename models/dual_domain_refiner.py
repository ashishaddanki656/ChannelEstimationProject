from tensorflow.keras.layers import Add, Concatenate, Conv2D, Input, ReLU
from tensorflow.keras.models import Model


def refinement_block(x, filters=64, residual_scale=0.2):
    shortcut = x

    x = Conv2D(filters, 3, padding="same")(x)
    x = ReLU()(x)
    x = Conv2D(filters, 3, padding="same")(x)
    x = residual_scale * x

    return Add()([shortcut, x])


def build_dual_domain_refiner(base_model, train_base=True, filters=64, num_refine_blocks=3):
    """Fine-tuning wrapper around the trained baseline estimator.

    The baseline prediction is preserved as the main estimate. A lightweight
    residual head learns only a correction, so training starts from the baseline
    behavior instead of from a random full model.
    """
    base_model.trainable = train_base

    inputs = Input(shape=(64, 64, 2), name="ls_input")
    base_prediction = base_model(inputs)

    x = Concatenate(name="refiner_context")([inputs, base_prediction])
    x = Conv2D(filters, 3, padding="same", activation="relu", name="refiner_stem")(x)

    for block_id in range(num_refine_blocks):
        x = refinement_block(x, filters=filters)

    correction = Conv2D(2, 1, padding="same", name="channel_correction")(x)
    outputs = Add(name="refined_channel")([base_prediction, correction])

    return Model(inputs, outputs, name="dual_domain_finetuned_refiner")
