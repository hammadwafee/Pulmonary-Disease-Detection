import os
import random
import shutil
import kagglehub

SEED = 42
TRAIN_PER_CLASS = 500
TEST_PER_CLASS = 50

random.seed(SEED)

print("[1/3] Downloading Chest X-ray dataset (~780 MB)...")
root_path = kagglehub.dataset_download("tawsifurrahman/covid19-radiography-database")
print(f"[INFO] Downloaded to: {root_path}")

CLASS_MAP = {
    "Normal": "Normal",
    "Viral Pneumonia": "Pneumonia",
    "COVID": "COVID19",
    "Lung_Opacity": "Other_Pulmonary",
}

os.makedirs("dataset/train", exist_ok=True)
os.makedirs("dataset/test", exist_ok=True)

print("[2/3] Organizing images into dataset/train and dataset/test...")
found_any = False

for dirpath, dirnames, filenames in os.walk(root_path):
    if os.path.basename(dirpath).lower() == "images":
        parent_name = os.path.basename(os.path.dirname(dirpath))
        if parent_name in CLASS_MAP:
            target_cls = CLASS_MAP[parent_name]
            imgs = [
                os.path.join(dirpath, f)
                for f in filenames
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
            ]
            if not imgs:
                continue
            found_any = True
            random.shuffle(imgs)

            train_imgs = imgs[:TRAIN_PER_CLASS]
            test_imgs = imgs[TRAIN_PER_CLASS : TRAIN_PER_CLASS + TEST_PER_CLASS]

            train_dir = os.path.join("dataset/train", target_cls)
            test_dir = os.path.join("dataset/test", target_cls)
            os.makedirs(train_dir, exist_ok=True)
            os.makedirs(test_dir, exist_ok=True)

            for src in train_imgs:
                shutil.copy2(src, os.path.join(train_dir, os.path.basename(src)))
            for src in test_imgs:
                shutil.copy2(src, os.path.join(test_dir, os.path.basename(src)))

            print(f"  -> {target_cls}: {len(train_imgs)} train, {len(test_imgs)} test")

if not found_any:
    raise RuntimeError(f"Expected class folders not found in {root_path}")

print("[3/3] Dataset ready!")