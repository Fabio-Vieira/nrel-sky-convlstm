import json
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sky_pred.data.dataset import create_circular_mask, build_tf_dataset
from sky_pred.models.convlstm import build_ConvLSTM


def load_sequences(filepath: Path):
    with open(filepath, "r") as f:
        data = json.load(f)
    return [(item["input_paths"], item["target_paths"]) for item in data]


def save_example_panel(x, y_true, y_pred, save_path: Path):
    """
    Save one panel with:
    - all 6 input frames
    - 2 ground-truth target frames
    - 2 predicted target frames
    """
    n_input = x.shape[0]
    n_target = y_true.shape[0]

    fig, axes = plt.subplots(2, n_input, figsize=(3 * n_input, 6))

    # Top row: input sequence
    for i in range(n_input):
        axes[0, i].imshow(x[i])
        axes[0, i].set_title(f"Input t-{n_input - i}")
        axes[0, i].axis("off")

    # Bottom row: ground truth and predictions
    # We will use first columns for GT and last columns for predictions if possible
    # For 6 inputs and 2 targets:
    # bottom row layout:
    # GT t+1, GT t+2, Pred t+1, Pred t+2, blank, blank
    bottom_titles = [
        "True t+1",
        "True t+2",
        "Pred t+1",
        "Pred t+2",
        "",
        "",
    ]
    bottom_images = [
        y_true[0],
        y_true[1],
        y_pred[0],
        y_pred[1],
        None,
        None,
    ]

    for i in range(n_input):
        if bottom_images[i] is not None:
            axes[1, i].imshow(bottom_images[i])
        axes[1, i].set_title(bottom_titles[i])
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    figures_dir = PROJECT_ROOT / "outputs" / "figures"
    splits_dir = PROJECT_ROOT / "outputs" / "splits"
    checkpoint_path = PROJECT_ROOT / "outputs" / "checkpoints" / "convlstm_best.keras"

    figures_dir.mkdir(parents=True, exist_ok=True)

    test_sequences = load_sequences(splits_dir / "test_sequences.json")

    # Reproducible random sample
    random.seed(42)
    sampled_sequences = random.sample(test_sequences, k=min(3, len(test_sequences)))

    image_size = (128, 128)
    batch_size = 1

    mask = create_circular_mask(image_size[0], image_size[1])

    sampled_ds = build_tf_dataset(
        sequences=sampled_sequences,
        mask=mask,
        size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )

    model = build_ConvLSTM(
        input_frames=6,
        output_frames=2,
        height=128,
        width=128,
        channels=3,
    )
    model.load_weights(checkpoint_path)

    saved = 0
    for x_batch, y_batch in sampled_ds:
        y_pred_batch = model.predict(x_batch, verbose=0)

        x = x_batch[0].numpy()
        y_true = y_batch[0].numpy()
        y_pred = y_pred_batch[0]

        save_path = figures_dir / f"prediction_example_{saved + 1}.png"
        save_example_panel(x, y_true, y_pred, save_path)

        print(f"Saved: {save_path}")
        saved += 1

    print(f"\nSaved {saved} prediction example panels to {figures_dir}")


if __name__ == "__main__":
    main()