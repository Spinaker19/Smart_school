import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from torch.utils.data import DataLoader


class OCRPostProcess:

    def __init__(self, model, dataset, results_path: str, device=None):
        self.model       = model
        self.dataset     = dataset
        self.results_path = results_path
        self.device      = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.idx_to_char = dataset.base.mapping          # {int → char}
        self.char_to_idx = dataset.char_to_idx           # {char → int}
        self.num_classes = dataset.num_classes

        self._y_true = None
        self._y_pred = None

    # ── Inference ─────────────────────────────────────────────────────────────
    def _run_inference(self, batch_size=256):
        if self._y_true is not None:
            return
        loader = DataLoader(self.dataset, batch_size=batch_size, shuffle=False, num_workers=4)
        self.model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for imgs, labels in loader:
                imgs = imgs.to(self.device)
                out  = self.model(imgs)
                y_pred.extend(out.argmax(1).cpu().tolist())
                y_true.extend(labels.tolist())
        self._y_true = np.array(y_true)
        self._y_pred = np.array(y_pred)

    def _save_fig(self, fig, name: str):
        plots_dir = os.path.join(self.results_path, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        fig.savefig(os.path.join(plots_dir, f"{name}.png"), dpi=150, bbox_inches="tight")

    # ── 1. Matrice de confusion ────────────────────────────────────────────────
    def confusion_matrix(self, show=True, save=False):
        self._run_inference()
        labels = sorted(self.idx_to_char.keys())
        chars  = [self.idx_to_char[i] for i in labels]
        n = len(labels)

        cm = np.zeros((n, n), dtype=int)
        for t, p in zip(self._y_true, self._y_pred):
            cm[t, p] += 1

        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        fig, ax = plt.subplots(figsize=(18, 16))
        sns.heatmap(cm_norm, ax=ax, cmap="Blues", vmin=0, vmax=1,
                    xticklabels=chars, yticklabels=chars,
                    linewidths=0, cbar_kws={"label": "Taux de prédiction"})
        ax.set_title("Matrice de confusion (normalisée)", fontsize=14)
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
        ax.tick_params(axis="both", labelsize=7)
        plt.tight_layout()
        if save:
            self._save_fig(fig, "confusion_matrix")
        if show:
            plt.show()
        plt.close("all")

    # ── 2. Accuracy par classe ─────────────────────────────────────────────────
    def accuracy_per_class(self, show=True, save=False):
        self._run_inference()
        labels = sorted(self.idx_to_char.keys())
        chars  = [self.idx_to_char[i] for i in labels]

        accs = []
        for i in labels:
            mask = self._y_true == i
            accs.append(self._y_pred[mask].mean() == i if mask.sum() == 0
                        else (self._y_pred[mask] == i).mean())

        sorted_pairs = sorted(zip(accs, chars), key=lambda x: x[0])
        accs_s, chars_s = zip(*sorted_pairs)

        colors = ["#d9534f" if a < 0.7 else "#f0a500" if a < 0.9 else "#5cb85c"
                  for a in accs_s]

        fig, ax = plt.subplots(figsize=(8, 14))
        ax.barh(chars_s, accs_s, color=colors, edgecolor="white")
        ax.axvline(0.7, color="red",    linestyle="--", linewidth=1, label="70%")
        ax.axvline(0.9, color="orange", linestyle="--", linewidth=1, label="90%")
        ax.set_title("Accuracy par classe")
        ax.set_xlabel("Accuracy")
        ax.set_xlim(0, 1)
        ax.legend()
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        if save:
            self._save_fig(fig, "accuracy_per_class")
        if show:
            plt.show()
        plt.close("all")

    # ── 3. Exemples corrects et incorrects ────────────────────────────────────
    def prediction_examples(self, n=16, show=True, save=False):
        self._run_inference()

        correct_idx   = np.where(self._y_true == self._y_pred)[0]
        incorrect_idx = np.where(self._y_true != self._y_pred)[0]
        np.random.seed(42)
        correct_idx   = np.random.choice(correct_idx,   min(n, len(correct_idx)),   replace=False)
        incorrect_idx = np.random.choice(incorrect_idx, min(n, len(incorrect_idx)), replace=False)

        def _plot_grid(indices, title, filename):
            cols = min(8, len(indices))
            rows = (len(indices) + cols - 1) // cols
            fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.8))
            axes = np.array(axes).reshape(-1)
            for ax, idx in zip(axes, indices):
                img, _ = self.dataset[int(idx)]
                ax.imshow(img.squeeze(0).numpy(), cmap="gray")
                true_char = self.idx_to_char[self._y_true[idx]]
                pred_char = self.idx_to_char[self._y_pred[idx]]
                color = "green" if true_char == pred_char else "red"
                ax.set_title(f"T:{true_char} P:{pred_char}", fontsize=8, color=color)
                ax.axis("off")
            for ax in axes[len(indices):]:
                ax.axis("off")
            fig.suptitle(title, fontsize=12)
            plt.tight_layout()
            if save:
                self._save_fig(fig, filename)
            if show:
                plt.show()
            plt.close("all")

        _plot_grid(correct_idx,   "Prédictions correctes",   "examples_correct")
        _plot_grid(incorrect_idx, "Prédictions incorrectes", "examples_incorrect")

    # ── 4. Baseline vs CNN ────────────────────────────────────────────────────
    def baseline_comparison(self, show=True, save=False):
        self._run_inference()

        # Baseline : prédire toujours la classe majoritaire
        majority_class = np.bincount(self._y_true).argmax()
        baseline_acc   = (self._y_true == majority_class).mean()
        model_acc      = (self._y_true == self._y_pred).mean()
        random_acc     = 1 / self.num_classes

        labels = [f"Aléatoire\n(1/{self.num_classes})", "Classe\nmajoritaire", "CNN"]
        values = [random_acc, baseline_acc, model_acc]
        colors = ["#d9534f", "#f0a500", "#5cb85c"]

        fig, ax = plt.subplots(figsize=(6, 5))
        bars = ax.bar(labels, values, color=colors, width=0.4, edgecolor="white")
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.1%}", ha="center", va="bottom", fontweight="bold")
        ax.set_title("Comparaison : baselines vs CNN")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        if save:
            self._save_fig(fig, "baseline_comparison")
        if show:
            plt.show()
        plt.close("all")

    # ── Tout générer d'un coup ────────────────────────────────────────────────
    def generate_all(self, show=True, save=False):
        self._run_inference()
        self.baseline_comparison(  show=show, save=save)
        self.accuracy_per_class(   show=show, save=save)
        self.confusion_matrix(     show=show, save=save)
        self.prediction_examples(  show=show, save=save)


if __name__ == "__main__":
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

    from main_ocr import OCR_CNN, LabeledDataset, DEVICE, TEST_IMAGES, TEST_LABELS, MAPPING_PATH
    from dataset.load_image_dataset import MyImageDataset

    RESULTS_PATH = "results/OCR_1st"
    MODEL_PATH   = os.path.join(RESULTS_PATH, "OCR_CNN", "model.pth")

    print("Loading dataset...")
    test_ds = LabeledDataset(MyImageDataset(TEST_IMAGES, TEST_LABELS, MAPPING_PATH))

    print("Loading model...")
    model = OCR_CNN(num_classes=test_ds.num_classes).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))

    pp = OCRPostProcess(model, test_ds, results_path=RESULTS_PATH, device=DEVICE)
    pp.generate_all(show=True, save=True)