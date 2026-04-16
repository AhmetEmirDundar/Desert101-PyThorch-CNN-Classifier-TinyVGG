import  torch
from pathlib import Path
import matplotlib.pyplot as plt
from typing import Dict, List

def calculate_accuracy(y_true, y_pred):
    y_true = y_true.to(y_pred.device)
    correct = (y_true == y_pred).sum().item()
    accuracy = correct / y_pred.size(0)
    return accuracy


def save_model(model: torch.nn.Module,
               target_dir: str,
               model_name: str):
    """Saves a PyTorch model to a target directory.

    Args:
      model: A target PyTorch model to save.
      target_dir: A directory for saving the model to.
      model_name: A filename for the saved model. Should include
        either ".pth" or ".pt" as the file extension.

    Example usage:
      save_model(model=model_0,
                 target_dir="models",
                 model_name=TinyVGG_model.pth")
    """
    # Create target directory
    target_dir_path = Path(target_dir)
    target_dir_path.mkdir(parents=True,
                          exist_ok=True)

    # Create model save path
    assert model_name.endswith(".pth") or model_name.endswith(".pt"), "model_name should end with '.pt' or '.pth'"
    model_save_path = target_dir_path / model_name

    # Save the model state_dict()
    print(f"[INFO] Saving model to: {model_save_path}")
    torch.save(obj=model.state_dict(),
               f=model_save_path)

"""def load_model(
        target_dir: str,
        model_name: str
)"""

def plot_loss_curves(results: Dict[str, List[float]]):
    """Plots training curves of a results dictionary."""
    # Get the loss values of the results dictionary(training and test)
    loss = results["train_loss"]
    test_loss = results["test_loss"]

    # Get the accuracy values of the results dictionary (training and test)
    accuracy = results["train_acc"]
    test_accuracy = results["test_acc"]

    # Figure out how mnay epochs there were
    epochs = range(len(results["train_loss"]))

    plt.figure(figsize=(15, 7))
    plt.style.use("seaborn-v0_8-whitegrid")

    # Plot the loss
    plt.subplot(1,2,1)
    plt.plot(epochs, loss, label="Train Loss", color="#FF007F", linewidth=2, marker='o', markersize=5)
    plt.plot(epochs, test_loss, label="Test Loss", color="#00E5FF", linewidth=2, linestyle='--', marker='s', markersize=5)
    plt.title("Loss", fontsize=14, color="white", fontweight="bold",pad=15)
    plt.xlabel("Epochs", fontsize=10)
    plt.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.3)
    plt.legend(fontsize=12)

    # Plot the accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, accuracy, label="Train Accuracy", color="#39FF14", linewidth=2, marker='o', markersize=5)
    plt.plot(epochs, test_accuracy, label="Test Accuracy", color="#FFD700", linewidth=2, linestyle='--', marker='s', markersize=5)
    plt.title("Accuracy", fontsize=14, color="white", fontweight="bold", pad=15)
    plt.xlabel("Epochs", fontsize=10)
    plt.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.3)
    plt.legend(fontsize=12)

    plt.tight_layout(pad=3.0)
    plot_dir = Path("plots")
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_save_path = plot_dir / "loss_accuracy_curves.png"
    plt.savefig(plot_save_path, dpi=300, bbox_inches="tight")
    print(f"[INFO] Plot saved to: {plot_save_path}")
    plt.show()

    def get_mean_and_std(loader):
        mean = 0.
        std = 0.
        total_images_count = 0
        for images, _ in loader:
            batch_samples = images.size(0)
            images = images.view(batch_samples, images.size(1), -1)
            mean += images.mean(2).sum(0)
            std += images.std(2).sum(0)
            total_images_count += batch_samples

        mean /= total_images_count
        std /= total_images_count
        return mean, std