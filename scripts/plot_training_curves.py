import json
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    # ====================== PATHS ======================
    PROJECT_ROOT = Path(__file__).resolve().parents[1]

    history_path = PROJECT_ROOT / "outputs" / "metrics" / "training_history.json"
    figures_dir = PROJECT_ROOT / "outputs" / "figures"

    figures_dir.mkdir(parents=True, exist_ok=True)

    # ====================== LOAD HISTORY ======================
    with open(history_path, "r") as f:
        history = json.load(f)

    epochs = range(1, len(history["loss"]) + 1)

    # ====================== LOSS PLOT ======================
    plt.figure()
    plt.plot(epochs, history["loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True)

    loss_path = figures_dir / "loss_curve.png"
    plt.savefig(loss_path, dpi=300, bbox_inches="tight")
    plt.close()

    # ====================== SSIM PLOT ======================
    plt.figure()
    plt.plot(epochs, history["mean_ssim"], label="Train SSIM")
    plt.plot(epochs, history["val_mean_ssim"], label="Validation SSIM")
    plt.xlabel("Epoch")
    plt.ylabel("SSIM")
    plt.title("Training vs Validation SSIM")
    plt.legend()
    plt.grid(True)

    ssim_path = figures_dir / "ssim_curve.png"
    plt.savefig(ssim_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved:")
    print(f" - {loss_path}")
    print(f" - {ssim_path}")


if __name__ == "__main__":
    main()