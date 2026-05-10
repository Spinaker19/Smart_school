import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset.load_image_dataset import MyImageDataset
from lib_ml.logger import Logger
from lib_ml.plotter import Plotter
from lib_ocr.postprocess import OCRPostProcess

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR     = os.path.join("dataset", "image_data")
TRAIN_IMAGES = os.path.join(DATA_DIR, "train-images-idx3-ubyte")
TRAIN_LABELS = os.path.join(DATA_DIR, "train-labels-idx1-ubyte")
TEST_IMAGES  = os.path.join(DATA_DIR, "test-images-idx3-ubyte")
TEST_LABELS  = os.path.join(DATA_DIR, "test-labels-idx1-ubyte")
MAPPING_PATH = os.path.join(DATA_DIR, "mapping.txt")

# ── Hyperparameters ───────────────────────────────────────────────────────────
BATCH_SIZE = 128
EPOCHS     = 10
LR         = 1e-3
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Dataset wrapper: converts str label → int index ──────────────────────────
class LabeledDataset(torch.utils.data.Dataset):
    def __init__(self, base_dataset):
        self.base = base_dataset
        # Build char → index from the mapping (sorted by index)
        self.char_to_idx = {
            ch: idx for idx, ch in base_dataset.mapping.items()
        }
        self.num_classes = len(self.char_to_idx)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, char = self.base[i]
        return img, self.char_to_idx[char]


# ── CNN ───────────────────────────────────────────────────────────────────────
class OCR_CNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),                 # 28 → 14
            nn.Dropout2d(0.25),

            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),                 # 14 → 7
            nn.Dropout2d(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ── Training / evaluation loops ───────────────────────────────────────────────
def train_epoch(model, loader, criterion, optimizer, epoch, total_epochs):
    model.train()
    total_loss, correct = 0.0, 0
    n_batches = len(loader)
    for i, (imgs, labels) in enumerate(loader, 1):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(imgs)
        correct    += (out.argmax(1) == labels).sum().item()
        print(f"\r  Epoch {epoch:02d}/{total_epochs} [train] {i}/{n_batches} ({100*i//n_batches:3d}%)", end="", flush=True)
    print()
    n = len(loader.dataset)
    return total_loss / n, correct / n


@torch.no_grad()
def eval_epoch(model, loader, criterion, epoch, total_epochs):
    model.eval()
    total_loss, correct = 0.0, 0
    n_batches = len(loader)
    for i, (imgs, labels) in enumerate(loader, 1):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        out  = model(imgs)
        loss = criterion(out, labels)
        total_loss += loss.item() * len(imgs)
        correct    += (out.argmax(1) == labels).sum().item()
        print(f"\r  Epoch {epoch:02d}/{total_epochs} [val]   {i}/{n_batches} ({100*i//n_batches:3d}%)", end="", flush=True)
    print()
    n = len(loader.dataset)
    return total_loss / n, correct / n


# ── Main ──────────────────────────────────────────────────────────────────────
MODEL_NAME = "OCR_CNN"

def main():
    Logger.info(f"Device: {DEVICE}")

    Logger.info("Loading datasets...")
    train_ds = LabeledDataset(MyImageDataset(TRAIN_IMAGES, TRAIN_LABELS, MAPPING_PATH))
    test_ds  = LabeledDataset(MyImageDataset(TEST_IMAGES,  TEST_LABELS,  MAPPING_PATH))
    Logger.info(f"Train: {len(train_ds)} samples | Test: {len(test_ds)} samples | Classes: {train_ds.num_classes}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model     = OCR_CNN(num_classes=train_ds.num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    Logger.add_description(
        f"OCR CNN on EMNIST\n"
        f"  batch_size={BATCH_SIZE}, epochs={EPOCHS}, lr={LR}\n"
        f"  device={DEVICE}, classes={train_ds.num_classes}\n"
    )

    train_accs, val_accs     = [], []
    train_losses, val_losses = [], []

    Logger.info("Starting training...")

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, epoch, EPOCHS)
        va_loss, va_acc = eval_epoch(model, test_loader,  criterion, epoch, EPOCHS)
        scheduler.step()

        train_accs.append(tr_acc);    val_accs.append(va_acc)
        train_losses.append(tr_loss); val_losses.append(va_loss)

        Logger.info(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
            f"val loss {va_loss:.4f} acc {va_acc:.4f}"
        )

    model_path = os.path.join(Logger._instance.results_path, MODEL_NAME, "model.pth")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(model.state_dict(), model_path)
    Logger.info(f"Model saved to {model_path}")

    Plotter.training_history(
        train_accs, val_accs, train_losses, val_losses,
        model_name=MODEL_NAME, show=True, save_path=True,
    )

    pp = OCRPostProcess(model, test_ds, Logger._instance.results_path, device=DEVICE)
    pp.generate_all(show=False, save=True)


if __name__ == "__main__":
    main()
