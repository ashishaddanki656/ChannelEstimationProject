from tensorflow.keras.layers import Input, Conv2D
from tensorflow.keras.models import Model

def build_cnn_model():

    inp = Input(shape=(64,64,2))

    x = Conv2D(64,3,padding='same',activation='relu')(inp)
    x = Conv2D(64,3,padding='same',activation='relu')(x)
    x = Conv2D(64,3,padding='same',activation='relu')(x)

    out = Conv2D(2,1,padding='same')(x)

    model = Model(inp,out)

    return model