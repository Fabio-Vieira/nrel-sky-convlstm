from pathlib import Path
import json
import sys

import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sky_pred.data.dataset import (
    index_images_by_timestamp,
    build_sequences,
    create_circular_mask,
    load_all_sequences,
    filter_corrupt_sequences,
    build_tf_dataset,
)
from sky_pred.models.convlstm import build_ConvLSTM
from sky_pred.training.losses import HybridSkyLoss


def save_sequences(sequences, filepath: Path) -> None:
    serializable = [
        {"input_paths": input_paths, "target_paths": target_paths}
        for input_paths, target_paths in sequences
    ]
    with open(filepath, "w") as f:
        json.dump(serializable, f, indent=2)


def chronological_split(sequences, train_frac=0.7, val_frac=0.15):
    n = len(sequences)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_sequences = sequences[:train_end]
    val_sequences = sequences[train_end:val_end]
    test_sequences = sequences[val_end:]

    return train_sequences, val_sequences, test_sequences


def mean_ssim(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    return tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))


def main():
    # ====================== CONFIG ======================
    image_dir = PROJECT_ROOT / "data" / "raw" / "images"
    output_dir = PROJECT_ROOT / "outputs"
    checkpoint_dir = output_dir / "checkpoints"
    metrics_dir = output_dir / "metrics"
    splits_dir = output_dir / "splits"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    input_length = 6
    prediction_length = 2
    step_seconds = 600
    image_size = (128, 128)
    batch_size = 4
    epochs = 3

    # ====================== DATA ======================
    print("Indexing images...")
    image_index = index_images_by_timestamp(str(image_dir))
    print(f"Indexed images: {len(image_index)}")

    print("Building sequences...")
    sequences = build_sequences(
        image_index,
        input_length=input_length,
        prediction_length=prediction_length,
        step_seconds=step_seconds,
    )
    print(f"Candidate sequences: {len(sequences)}")

    sequences = load_all_sequences(sequences)
    print(f"Existing-file sequences: {len(sequences)}")

    sequences = filter_corrupt_sequences(sequences)
    print(f"Valid sequences after corruption filter: {len(sequences)}")

    if len(sequences) == 0:
        raise ValueError("No valid sequences found.")

    # Keep chronological order to reduce leakage across overlapping windows
    train_sequences, val_sequences, test_sequences = chronological_split(
        sequences,
        train_frac=0.70,
        val_frac=0.15,
    )

    if len(train_sequences) == 0 or len(val_sequences) == 0 or len(test_sequences) == 0:
        raise ValueError("One of the data splits is empty. Check dataset size or split fractions.")

    print(f"Train sequences: {len(train_sequences)}")
    print(f"Validation sequences: {len(val_sequences)}")
    print(f"Test sequences: {len(test_sequences)}")

    save_sequences(train_sequences, splits_dir / "train_sequences.json")
    save_sequences(val_sequences, splits_dir / "val_sequences.json")
    save_sequences(test_sequences, splits_dir / "test_sequences.json")

    mask = create_circular_mask(image_size[0], image_size[1])

    train_ds = build_tf_dataset(
        sequences=train_sequences,
        mask=mask,
        size=image_size,
        batch_size=batch_size,
        shuffle=True,
    )

    val_ds = build_tf_dataset(
        sequences=val_sequences,
        mask=mask,
        size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )

    # ====================== MODEL ======================
    print("Building model...")
    model = build_ConvLSTM(
        input_frames=input_length,
        output_frames=prediction_length,
        height=image_size[0],
        width=image_size[1],
        channels=3,
    )

    loss_fn = HybridSkyLoss(
        alpha_mae=0.1,
        alpha_mse=0.0,
        alpha_ssim=0.6,
        alpha_perceptual=0.3,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4, clipnorm=1.0),
        loss=loss_fn,
        metrics=[
            tf.keras.metrics.MeanAbsoluteError(name="mae"),
            mean_ssim,
        ],
    )

    model.summary()

    # ====================== CALLBACKS ======================
    checkpoint_path = checkpoint_dir / "convlstm_best.keras"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    # ====================== TRAIN ======================
    print("Training model...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )

    # ====================== SAVE HISTORY ======================
    history_path = metrics_dir / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(history.history, f, indent=2)

    print(f"Training history saved to: {history_path}")
    print(f"Best model checkpoint saved to: {checkpoint_path}")
    print(f"Saved data splits to: {splits_dir}")


if __name__ == "__main__":
    main()