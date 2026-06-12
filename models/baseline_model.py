import tensorflow as tf

from tensorflow.keras.layers import (

    Input,
    Conv2D,
    BatchNormalization,
    ReLU,
    Add,
    Concatenate,
    GlobalAveragePooling2D,
    Dense,
    Reshape,
    Multiply,
    LayerNormalization,
    MultiHeadAttention
)

from tensorflow.keras.models import Model

# =========================================================
# SE BLOCK
# =========================================================

def se_block(x, filters, ratio=8):

    se = GlobalAveragePooling2D()(x)

    se = Dense(

        filters // ratio,

        activation='relu'

    )(se)

    se = Dense(

        filters,

        activation='sigmoid'

    )(se)

    se = Reshape((1,1,filters))(se)

    return Multiply()([x, se])

# =========================================================
# MULTI-SCALE BLOCK
# =========================================================

def multi_scale_block(x, filters):

    conv3 = Conv2D(

        filters,

        (3,3),

        padding='same',

        activation='relu'

    )(x)

    conv5 = Conv2D(

        filters,

        (5,5),

        padding='same',

        activation='relu'

    )(x)

    conv7 = Conv2D(

        filters,

        (7,7),

        padding='same',

        activation='relu'

    )(x)

    out = Concatenate()([

        conv3,
        conv5,
        conv7
    ])

    out = Conv2D(

        filters,

        (1,1),

        padding='same'

    )(out)

    return out

# =========================================================
# RESIDUAL BLOCK
# =========================================================

def residual_block(x, filters):

    shortcut = x

    out = BatchNormalization()(x)

    out = ReLU()(out)

    out = Conv2D(

        filters,

        (3,3),

        padding='same'

    )(out)

    out = BatchNormalization()(out)

    out = ReLU()(out)

    out = Conv2D(

        filters,

        (3,3),

        padding='same'

    )(out)

    out = se_block(out, filters)

    out = 0.2 * out

    return Add()([shortcut, out])

# =========================================================
# TRANSFORMER BLOCK
# =========================================================

def transformer_block(x, num_heads=4):

    b, h, w, c = x.shape

    reshaped = tf.keras.layers.Reshape(

        (h*w, c)

    )(x)

    attention = MultiHeadAttention(

        num_heads=num_heads,

        key_dim=c//num_heads

    )(reshaped, reshaped)

    x1 = Add()([reshaped, attention])

    x1 = LayerNormalization()(x1)

    ff = Dense(c*2, activation='relu')(x1)

    ff = Dense(c)(ff)

    x2 = Add()([x1, ff])

    x2 = LayerNormalization()(x2)

    out = tf.keras.layers.Reshape(

        (h, w, c)

    )(x2)

    return out

# =========================================================
# BUILD MODEL
# =========================================================

def build_hybrid_model():

    inputs = Input(shape=(64,64,2))

    # =====================================================
    # INITIAL FEATURE EXTRACTION
    # =====================================================

    x = Conv2D(

        64,

        (3,3),

        padding='same'

    )(inputs)

    # =====================================================
    # MULTI-SCALE BLOCK
    # =====================================================

    x = multi_scale_block(x, 64)

    # =====================================================
    # RESIDUAL BLOCKS
    # =====================================================

    for _ in range(4):

        x = residual_block(x, 64)

    # =====================================================
    # TRANSFORMER
    # =====================================================

    x = transformer_block(x)

    # =====================================================
    # RECONSTRUCTION
    # =====================================================

    x = Conv2D(

        64,

        (3,3),

        padding='same',

        activation='relu'

    )(x)

    outputs = Conv2D(

        2,

        (1,1),

        padding='same'

    )(x)

    model = Model(inputs, outputs)

    return model

# =========================================================
# TEST MODEL
# =========================================================

if __name__ == "__main__":

    model = build_hybrid_model()

    model.summary()