import os
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -------- FAST CONFIG --------
DATA_DIR = "dataset/train"
MODEL_PATH = "models/pulmonary_mobilenetv2.pth"
METRICS_PATH = "models/metrics.json"
CM_PATH = "static/confusion_matrix.png"

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 6
LR = 0.0005
MAX_IMAGES_PER_CLASS = 500  # Fast training er jonno cap (proyojon hole barate paro)
SEED = 42
# -----------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print(f"[INFO] Using device: {device}")

# PPT Preprocessing & Augmentation
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

full_train_ds = datasets.ImageFolder(DATA_DIR, transform=train_tf)
full_val_ds = datasets.ImageFolder(DATA_DIR, transform=val_tf)
class_names = full_train_ds.classes
num_classes = len(class_names)
print(f"[INFO] Detected Classes ({num_classes}): {class_names}")

# Balanced cap + 80/20 stratified split
train_indices, val_indices = [], []
targets = np.array(full_train_ds.targets)

for cls_idx in range(num_classes):
    cls_idxs = np.where(targets == cls_idx)[0].tolist()
    random.shuffle(cls_idxs)
    cls_idxs = cls_idxs[:MAX_IMAGES_PER_CLASS]
    split = int(0.8 * len(cls_idxs))
    train_indices.extend(cls_idxs[:split])
    val_indices.extend(cls_idxs[split:])

train_loader = DataLoader(Subset(full_train_ds, train_indices), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(Subset(full_val_ds, val_indices), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"[INFO] Training images: {len(train_indices)} | Validation images: {len(val_indices)}")

# Lightweight CNN: MobileNetV2 (Depthwise Separable Convolutions)
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

# Freeze early layers, fine-tune last 3 blocks + classifier for high X-ray accuracy
for param in model.features.parameters():
    param.requires_grad = False
for param in model.features[-3:].parameters():
    param.requires_grad = True

model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.last_channel, num_classes)
)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)

best_acc = 0.0
start_time = time.time()

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0.0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    # Validation
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            preds = model(imgs).argmax(dim=1).cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(labels.numpy())

    val_acc = accuracy_score(y_true, y_pred)
    print(f"Epoch [{epoch}/{EPOCHS}] - Loss: {running_loss/len(train_loader):.4f} | Val Acc: {val_acc*100:.2f}%")

    if val_acc >= best_acc:
        best_acc = val_acc
        torch.save({
            "model_state_dict": model.state_dict(),
            "class_names": class_names
        }, MODEL_PATH)

train_duration = time.time() - start_time

# Reload best model for final metrics & benchmark
checkpoint = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

y_true, y_pred = [], []
with torch.no_grad():
    for imgs, labels in val_loader:
        imgs = imgs.to(device)
        preds = model(imgs).argmax(dim=1).cpu().numpy()
        y_pred.extend(preds)
        y_true.extend(labels.numpy())

acc = accuracy_score(y_true, y_pred)
prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

# Confusion Matrix save
cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax, cmap="Blues", colorbar=False)
plt.title("Pulmonary Disease Detection - Confusion Matrix")
plt.tight_layout()
plt.savefig(CM_PATH, dpi=150)
plt.close()

# Benchmark inference time per image
dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(device)
with torch.no_grad():
    for _ in range(5):
        _ = model(dummy)
    t0 = time.time()
    for _ in range(50):
        _ = model(dummy)
    avg_ms = ((time.time() - t0) / 50) * 1000

model_size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
total_params = sum(p.numel() for p in model.parameters())

metrics = {
    "model_architecture": "MobileNetV2 (Depthwise Separable CNN)",
    "classes": class_names,
    "accuracy": round(acc * 100, 2),
    "precision": round(prec * 100, 2),
    "recall": round(rec * 100, 2),
    "f1_score": round(f1 * 100, 2),
    "model_size_mb": round(model_size_mb, 2),
    "total_parameters": total_params,
    "avg_inference_ms": round(avg_ms, 2),
    "training_time_sec": round(train_duration, 1),
}

with open(METRICS_PATH, "w") as f:
    json.dump(metrics, f, indent=2)

print("\n=== TRAINING COMPLETE ===")
print(json.dumps(metrics, indent=2))