from tensorflow.keras.layers import *
from tensorflow.keras.models import Model

def residual_block(x):

    shortcut = x

    x = Conv2D(64,3,padding='same')(x)
    x = ReLU()(x)

    x = Conv2D(64,3,padding='same')(x)

    x = Add()([shortcut,x])

    return x

def build_residual_model():

    inp = Input(shape=(64,64,2))

    x = Conv2D(64,3,padding='same')(inp)

    for _ in range(6):
        x = residual_block(x)

    out = Conv2D(2,1,padding='same')(x)

    return Model(inp,out)