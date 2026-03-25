import tensorflow as tf

def mean_ssim(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    return tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))

def ssim_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """
    Structural similarity loss.
    Returns 1 - mean SSIM so that lower is better.
    """
    ssim = tf.image.ssim(y_true, y_pred, max_val=1.0)
    return 1.0 - tf.reduce_mean(ssim)


def mae_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    return tf.reduce_mean(tf.abs(y_true - y_pred))


def mse_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    return tf.reduce_mean(tf.square(y_true - y_pred))


class PerceptualLoss(tf.keras.losses.Loss):
    """
    Perceptual loss based on VGG16 feature maps.
    Assumes inputs are in [0, 1].
    """

    def __init__(self, layer_name: str = "block3_conv3", name: str = "perceptual_loss"):
        super().__init__(name=name)

        vgg = tf.keras.applications.VGG16(
            include_top=False,
            weights="imagenet",
            input_shape=(128, 128, 3),
        )
        vgg.trainable = False

        output = vgg.get_layer(layer_name).output
        self.feature_extractor = tf.keras.Model(inputs=vgg.input, outputs=output)
        self.feature_extractor.trainable = False

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        """
        y_true, y_pred shape: (batch, time, H, W, C)
        """
        shape = tf.shape(y_true)
        batch_size = shape[0]
        time_steps = shape[1]
        height = shape[2]
        width = shape[3]
        channels = shape[4]

        y_true_reshaped = tf.reshape(y_true, (-1, height, width, channels))
        y_pred_reshaped = tf.reshape(y_pred, (-1, height, width, channels))

        y_true_vgg = tf.keras.applications.vgg16.preprocess_input(y_true_reshaped * 255.0)
        y_pred_vgg = tf.keras.applications.vgg16.preprocess_input(y_pred_reshaped * 255.0)

        true_features = self.feature_extractor(y_true_vgg)
        pred_features = self.feature_extractor(y_pred_vgg)

        return tf.reduce_mean(tf.abs(true_features - pred_features))


class HybridSkyLoss(tf.keras.losses.Loss):
    """
    Weighted combination of MAE, MSE, SSIM, and perceptual loss.
    """

    def __init__(
        self,
        alpha_mae: float = 0.3,
        alpha_mse: float = 0.1,
        alpha_ssim: float = 0.4,
        alpha_perceptual: float = 0.2,
        perceptual_layer: str = "block3_conv3",
        name: str = "hybrid_sky_loss",
    ):
        super().__init__(name=name)
        self.alpha_mae = alpha_mae
        self.alpha_mse = alpha_mse
        self.alpha_ssim = alpha_ssim
        self.alpha_perceptual = alpha_perceptual
        self.perceptual_loss = PerceptualLoss(layer_name=perceptual_layer)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        loss_mae = mae_loss(y_true, y_pred)
        loss_mse = mse_loss(y_true, y_pred)
        loss_ssim = ssim_loss(y_true, y_pred)
        loss_perceptual = self.perceptual_loss(y_true, y_pred)

        total_loss = (
            self.alpha_mae * loss_mae
            + self.alpha_mse * loss_mse
            + self.alpha_ssim * loss_ssim
            + self.alpha_perceptual * loss_perceptual
        )
        return total_loss