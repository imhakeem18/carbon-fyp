"""
train_cnn_cifar10.py

Trains a small CNN FROM SCRATCH on CIFAR-10, instrumented with CodeCarbon
to log energy use and estimated CO2 emissions per run.

Matches the data layout produced by download_cifar10.py:
    ./data/cifar-10-batches-py/  (standard torchvision CIFAR10 format)

Environment variables (all optional, sensible defaults provided so you can
smoke-test with zero configuration first):

    REGION_TAG    - free-text label for this run, e.g. "local-test", "aws-us-east-1"
                    (default: "local-test")
    COUNTRY_ISO   - 3-letter ISO code for CodeCarbon's offline tracker,
                    e.g. "LKA" (Sri Lanka), "USA", "GBR"
                    (default: "LKA")
    EPOCHS        - number of training epochs (default: 1)
    SUBSET_SIZE   - number of TRAINING images to use, for fast smoke tests.
                    Set to 0 or leave unset to use the full 50,000-image
                    training set. (default: 200, i.e. smoke-test mode)

USAGE (PowerShell):
    .\venv\Scripts\Activate.ps1

    # 1) Smoke test (fast, ~a minute or two, proves the pipeline works)
    $env:REGION_TAG="local-smoketest"; $env:COUNTRY_ISO="LKA"; $env:EPOCHS="1"; $env:SUBSET_SIZE="200"
    python train_cnn_cifar10.py

    # 2) Full real run (slower - do this once the smoke test succeeds)
    $env:REGION_TAG="local-full-run1"; $env:COUNTRY_ISO="LKA"; $env:EPOCHS="5"; $env:SUBSET_SIZE="0"
    python train_cnn_cifar10.py

Output:
    emissions_logs/emissions_<REGION_TAG>.csv   <- CodeCarbon's per-run log
    Console output showing training loss/accuracy per epoch.
"""

import os
import time
import sys

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

try:
    from codecarbon import OfflineEmissionsTracker
except ImportError:
    print("ERROR: codecarbon is not installed in this environment.")
    print("Run: pip install codecarbon --break-system-packages   (or just pip install codecarbon)")
    sys.exit(1)


# ---------------------------------------------------------------------------
# 1. Read configuration from environment variables
# ---------------------------------------------------------------------------
REGION_TAG = os.environ.get("REGION_TAG", "local-test")
COUNTRY_ISO = os.environ.get("COUNTRY_ISO", "LKA")
EPOCHS = int(os.environ.get("EPOCHS", "1"))
SUBSET_SIZE = int(os.environ.get("SUBSET_SIZE", "200"))  # 0 means "use full dataset"

print(f"Config -> REGION_TAG={REGION_TAG}  COUNTRY_ISO={COUNTRY_ISO}  "
      f"EPOCHS={EPOCHS}  SUBSET_SIZE={'FULL' if SUBSET_SIZE == 0 else SUBSET_SIZE}")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# ---------------------------------------------------------------------------
# 2. Load CIFAR-10 (already downloaded by download_cifar10.py, so download=False)
# ---------------------------------------------------------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

print("Loading CIFAR-10 from ./data ...")
train_set = torchvision.datasets.CIFAR10(root="./data", train=True, download=False, transform=transform)
test_set = torchvision.datasets.CIFAR10(root="./data", train=False, download=False, transform=transform)

if SUBSET_SIZE and SUBSET_SIZE > 0:
    train_set = Subset(train_set, list(range(min(SUBSET_SIZE, len(train_set)))))
    # keep test set small too during smoke tests, proportionally
    test_subset_size = max(100, SUBSET_SIZE // 4)
    test_set = Subset(test_set, list(range(min(test_subset_size, len(test_set)))))

train_loader = DataLoader(train_set, batch_size=32, shuffle=True, num_workers=0)
test_loader = DataLoader(test_set, batch_size=32, shuffle=False, num_workers=0)

print(f"Training on {len(train_set)} images, evaluating on {len(test_set)} images.")


# ---------------------------------------------------------------------------
# 3. Define a small CNN (trained FROM SCRATCH - no pretrained weights)
# ---------------------------------------------------------------------------
class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 32x16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 64x8x8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128), nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


model = SmallCNN().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)


# ---------------------------------------------------------------------------
# 4. Train, with CodeCarbon tracking wrapped around the whole training loop
# ---------------------------------------------------------------------------
os.makedirs("emissions_logs", exist_ok=True)

tracker = OfflineEmissionsTracker(
    project_name=f"cnn_cifar10_{REGION_TAG}",
    country_iso_code=COUNTRY_ISO,
    output_dir="emissions_logs",
    output_file=f"emissions_{REGION_TAG}.csv",
    log_level="warning",
)

tracker.start()
start_time = time.time()

try:
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_loss = running_loss / total
        train_acc = 100.0 * correct / total
        print(f"Epoch {epoch}/{EPOCHS} - train_loss: {train_loss:.4f} - train_acc: {train_acc:.2f}%")

    # Quick test-set evaluation after training
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    test_acc = 100.0 * correct / total if total > 0 else 0.0
    print(f"Test accuracy: {test_acc:.2f}%")

finally:
    emissions = tracker.stop()
    elapsed = time.time() - start_time
    print(f"\nDone in {elapsed:.1f}s. Estimated emissions for this run: {emissions:.6f} kg CO2eq")
    print(f"Full CodeCarbon log written to: emissions_logs/emissions_{REGION_TAG}.csv")