import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sky_pred.data.dataset import create_circular_mask, build_tf_dataset
from sky_pred.training.losses import HybridSkyLoss, mean_ssim


def load_sequences(filepath: Path):
    with open(filepath, "r") as f:
        data = json.load(f)
    return [(item["input_paths"], item["target_paths"]) for item in data]


def batch_ssim_and_mae(y_true, y_pred):
    """
    y_true, y_pred: tensors of shape (B, F, H, W, C) in [0,1]
    Returns:
        mean_ssim, per_frame_ssim, mean_mae, per_frame_mae
    """
    y_true = tf.convert_to_tensor(y_true, dtype=tf.float32)
    y_pred = tf.convert_to_tensor(y_pred, dtype=tf.float32)

    shape = tf.shape(y_true)
    B, F, H, W, C = shape[0], shape[1], shape[2], shape[3], shape[4]

    y_true_flat = tf.reshape(y_true, (-1, H, W, C))
    y_pred_flat = tf.reshape(y_pred, (-1, H, W, C))

    ssim_vals = tf.image.ssim(y_true_flat, y_pred_flat, max_val=1.0)
    ssim_vals = tf.reshape(ssim_vals, (B, F))

    per_frame_ssim = tf.reduce_mean(ssim_vals, axis=0).numpy()
    mean_ssim_value = float(tf.reduce_mean(ssim_vals).numpy())

    mae_flat = tf.reduce_mean(tf.abs(y_true_flat - y_pred_flat), axis=[1, 2, 3])
    mae_vals = tf.reshape(mae_flat, (B, F))

    per_frame_mae = tf.reduce_mean(mae_vals, axis=0).numpy()
    mean_mae_value = float(tf.reduce_mean(mae_vals).numpy())

    return mean_ssim_value, per_frame_ssim, mean_mae_value, per_frame_mae


def evaluate_model_and_persistence(model, dataset):
    model_ssim_list = []
    model_mae_list = []
    persist_ssim_list = []
    persist_mae_list = []

    model_per_frame_ssim = None
    model_per_frame_mae = None
    persist_per_frame_ssim = None
    persist_per_frame_mae = None

    total_batches = 0

    for batch_x, batch_y in tqdm(dataset, desc="Evaluating test set"):
        preds = model.predict(batch_x, verbose=0)

        last_input = batch_x[:, -1, ...]
        persistence = np.repeat(
            np.expand_dims(last_input, axis=1),
            repeats=preds.shape[1],
            axis=1,
        )

        m_ssim, m_per_ssim, m_mae, m_per_mae = batch_ssim_and_mae(batch_y, preds)
        p_ssim, p_per_ssim, p_mae, p_per_mae = batch_ssim_and_mae(batch_y, persistence)

        model_ssim_list.append(m_ssim)
        model_mae_list.append(m_mae)
        persist_ssim_list.append(p_ssim)
        persist_mae_list.append(p_mae)

        if model_per_frame_ssim is None:
            model_per_frame_ssim = np.zeros_like(m_per_ssim, dtype=float)
            model_per_frame_mae = np.zeros_like(m_per_mae, dtype=float)
            persist_per_frame_ssim = np.zeros_like(p_per_ssim, dtype=float)
            persist_per_frame_mae = np.zeros_like(p_per_mae, dtype=float)

        model_per_frame_ssim += m_per_ssim
        model_per_frame_mae += m_per_mae
        persist_per_frame_ssim += p_per_ssim
        persist_per_frame_mae += p_per_mae

        total_batches += 1

    results = {
        "model_mean_ssim": float(np.mean(model_ssim_list)),
        "model_mean_mae": float(np.mean(model_mae_list)),
        "persist_mean_ssim": float(np.mean(persist_ssim_list)),
        "persist_mean_mae": float(np.mean(persist_mae_list)),
        "model_per_frame_ssim": (model_per_frame_ssim / total_batches).tolist(),
        "model_per_frame_mae": (model_per_frame_mae / total_batches).tolist(),
        "persist_per_frame_ssim": (persist_per_frame_ssim / total_batches).tolist(),
        "persist_per_frame_mae": (persist_per_frame_mae / total_batches).tolist(),
    }

    return results


def save_summary_table(results: dict, metrics_dir: Path):
    summary_df = pd.DataFrame(
        {
            "metric": ["SSIM", "MAE"],
            "model": [
                results["model_mean_ssim"],
                results["model_mean_mae"],
            ],
            "persistence": [
                results["persist_mean_ssim"],
                results["persist_mean_mae"],
            ],
        }
    )

    summary_df["absolute_improvement"] = [
        summary_df.loc[0, "model"] - summary_df.loc[0, "persistence"],   # SSIM higher is better
        summary_df.loc[1, "persistence"] - summary_df.loc[1, "model"],   # MAE lower is better
    ]

    summary_df["percent_improvement"] = [
        100.0 * (summary_df.loc[0, "model"] - summary_df.loc[0, "persistence"]) / max(summary_df.loc[0, "persistence"], 1e-8),
        100.0 * (summary_df.loc[1, "persistence"] - summary_df.loc[1, "model"]) / max(summary_df.loc[1, "persistence"], 1e-8),
    ]

    summary_path = metrics_dir / "test_metrics_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    return summary_df, summary_path


def save_per_frame_table(results: dict, metrics_dir: Path):
    n_frames = len(results["model_per_frame_ssim"])

    per_frame_df = pd.DataFrame(
        {
            "frame": [f"t+{i+1}" for i in range(n_frames)],
            "model_ssim": results["model_per_frame_ssim"],
            "persistence_ssim": results["persist_per_frame_ssim"],
            "model_mae": results["model_per_frame_mae"],
            "persistence_mae": results["persist_per_frame_mae"],
        }
    )

    per_frame_df["ssim_improvement"] = per_frame_df["model_ssim"] - per_frame_df["persistence_ssim"]
    per_frame_df["mae_improvement"] = per_frame_df["persistence_mae"] - per_frame_df["model_mae"]

    per_frame_path = metrics_dir / "test_metrics_per_frame.csv"
    per_frame_df.to_csv(per_frame_path, index=False)

    return per_frame_df, per_frame_path


def save_improvement_table(summary_df: pd.DataFrame, per_frame_df: pd.DataFrame, metrics_dir: Path):
    improvement_rows = []

    for _, row in summary_df.iterrows():
        improvement_rows.append(
            {
                "scope": "overall",
                "target": row["metric"],
                "absolute_improvement": row["absolute_improvement"],
                "percent_improvement": row["percent_improvement"],
            }
        )

    for _, row in per_frame_df.iterrows():
        improvement_rows.append(
            {
                "scope": row["frame"],
                "target": "SSIM",
                "absolute_improvement": row["ssim_improvement"],
                "percent_improvement": 100.0 * row["ssim_improvement"] / max(row["persistence_ssim"], 1e-8),
            }
        )
        improvement_rows.append(
            {
                "scope": row["frame"],
                "target": "MAE",
                "absolute_improvement": row["mae_improvement"],
                "percent_improvement": 100.0 * row["mae_improvement"] / max(row["persistence_mae"], 1e-8),
            }
        )

    improvement_df = pd.DataFrame(improvement_rows)
    improvement_path = metrics_dir / "test_metrics_improvement_vs_persistence.csv"
    improvement_df.to_csv(improvement_path, index=False)

    return improvement_df, improvement_path


def save_summary_png(summary_df: pd.DataFrame, figures_dir: Path):
    display_df = summary_df.copy()
    for col in ["model", "persistence", "absolute_improvement", "percent_improvement"]:
        display_df[col] = display_df[col].map(lambda x: f"{x:.4f}")

    fig, ax = plt.subplots(figsize=(10, 2.5))
    ax.axis("off")

    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)

    plt.tight_layout()
    png_path = figures_dir / "test_metrics_summary_table.png"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close()

    return png_path


def main():
    metrics_dir = PROJECT_ROOT / "outputs" / "metrics"
    figures_dir = PROJECT_ROOT / "outputs" / "figures"
    splits_dir = PROJECT_ROOT / "outputs" / "splits"
    checkpoint_path = PROJECT_ROOT / "outputs" / "checkpoints" / "convlstm_best.keras"

    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    test_sequences = load_sequences(splits_dir / "test_sequences.json")

    image_size = (128, 128)
    batch_size = 4

    mask = create_circular_mask(image_size[0], image_size[1])

    test_ds = build_tf_dataset(
        sequences=test_sequences,
        mask=mask,
        size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )

    model = tf.keras.models.load_model(
        checkpoint_path,
        custom_objects={
            "HybridSkyLoss": HybridSkyLoss,
            "mean_ssim": mean_ssim,
        },
    )

    results = evaluate_model_and_persistence(model, test_ds)

    with open(metrics_dir / "test_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    summary_df, summary_path = save_summary_table(results, metrics_dir)
    per_frame_df, per_frame_path = save_per_frame_table(results, metrics_dir)
    improvement_df, improvement_path = save_improvement_table(summary_df, per_frame_df, metrics_dir)
    png_path = save_summary_png(summary_df, figures_dir)

    print("Saved evaluation outputs:")
    print(f" - {metrics_dir / 'test_metrics.json'}")
    print(f" - {summary_path}")
    print(f" - {per_frame_path}")
    print(f" - {improvement_path}")
    print(f" - {png_path}")

    print("\nOverall summary:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()