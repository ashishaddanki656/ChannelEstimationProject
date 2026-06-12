import tensorflow as tf
from tensorflow.keras.layers import (
    Add,
    Concatenate,
    Conv2D,
    Conv2DTranspose,
    Dense,
    Dropout,
    Input,
    Layer,
    LayerNormalization,
    MultiHeadAttention,
    Reshape,
)
from tensorflow.keras.models import Model


@tf.keras.utils.register_keras_serializable(package="ChannelEstimation")
class LearnedPositionEmbedding(Layer):
    def build(self, input_shape):
        self.position_embedding = self.add_weight(
            name="position_embedding",
            shape=(1, int(input_shape[1]), int(input_shape[2])),
            initializer="truncated_normal",
            trainable=True,
        )

    def call(self, inputs):
        return inputs + self.position_embedding

    def get_config(self):
        return super().get_config()


def conv_block(x, filters):
    x = Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = Conv2D(filters, 3, padding="same", activation="relu")(x)
    return x


def transformer_encoder_block(x, embed_dim, num_heads, mlp_ratio=4, dropout_rate=0.05):
    shortcut = x
    x = LayerNormalization(epsilon=1e-6)(x)
    x = MultiHeadAttention(
        num_heads=num_heads,
        key_dim=embed_dim // num_heads,
        dropout=dropout_rate,
    )(x, x)
    x = Dropout(dropout_rate)(x)
    x = Add()([shortcut, x])

    shortcut = x
    x = LayerNormalization(epsilon=1e-6)(x)
    x = Dense(embed_dim * mlp_ratio, activation=tf.nn.gelu)(x)
    x = Dropout(dropout_rate)(x)
    x = Dense(embed_dim)(x)
    x = Dropout(dropout_rate)(x)
    return Add()([shortcut, x])


def build_transformer_model(
    embed_dim=128,
    num_heads=8,
    depth=4,
    dropout_rate=0.03,
):
    inputs = Input(shape=(64, 64, 2))

    skip_64 = conv_block(inputs, 64)
    x = Conv2D(96, 3, strides=2, padding="same", activation="relu")(skip_64)
    skip_32 = conv_block(x, 96)
    x = Conv2D(embed_dim, 3, strides=2, padding="same", activation="relu")(skip_32)
    x = conv_block(x, embed_dim)

    patch_grid = 16
    num_patches = patch_grid * patch_grid
    x = Reshape((num_patches, embed_dim))(x)
    x = LearnedPositionEmbedding(name="learned_2d_position_embedding")(x)

    for _ in range(depth):
        x = transformer_encoder_block(
            x,
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout_rate=dropout_rate,
        )

    x = LayerNormalization(epsilon=1e-6)(x)
    x = Reshape((patch_grid, patch_grid, embed_dim))(x)

    x = Conv2DTranspose(96, 3, strides=2, padding="same", activation="relu")(x)
    x = Concatenate()([x, skip_32])
    x = conv_block(x, 96)

    x = Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu")(x)
    x = Concatenate()([x, skip_64])
    x = conv_block(x, 64)

    x = Conv2D(32, 3, padding="same", activation="relu")(x)
    correction = Conv2D(
        2,
        1,
        padding="same",
        kernel_initializer="zeros",
        bias_initializer="zeros",
        name="channel_correction",
    )(x)

    outputs = Add(name="refined_channel")([inputs, correction])
    return Model(inputs, outputs, name="transformer_unet_channel_estimator")


if __name__ == "__main__":
    model = build_transformer_model()
    model.summary()
