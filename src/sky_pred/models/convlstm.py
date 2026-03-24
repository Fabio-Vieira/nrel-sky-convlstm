import tensorflow as tf
from tensorflow.keras import layers, models

def build_ConvLSTM(input_frames=6, output_frames=2,
                         height=128, width=128, channels=3):
    inputs = layers.Input(shape=(input_frames, height, width, channels))

    # ENCODER (one ConvLSTM, keeps memory)
    encoded = layers.ConvLSTM2D(
        64, 3, padding="same", return_sequences=False,
        activation="tanh", recurrent_activation="hard_sigmoid",
        kernel_initializer="he_normal"
    )(inputs)  # (B, H, W, 64)

    x = encoded
    outputs = []

    for i in range(output_frames):
        # Expand time dimension
        x = layers.Lambda(lambda t: tf.expand_dims(t, axis=1))(x)

        # Recurrent step
        x = layers.ConvLSTM2D(
            64, 3, padding="same", return_sequences=False,
            activation="tanh",
            recurrent_activation="hard_sigmoid",
            kernel_initializer="he_normal",
            recurrent_dropout=0.1 if i > 0 else 0.0 
        )(x)

        frame = layers.Conv2D(
            channels, 3, padding="same", activation="sigmoid",
            kernel_initializer="he_normal"
        )(x)

        outputs.append(frame)

    out = layers.Lambda(lambda t: tf.stack(t, axis=1))(outputs)
    model = models.Model(inputs, out)
    return model