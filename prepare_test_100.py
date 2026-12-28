import os
import csv
import glob
import random
import shutil

# Jodi dataset/test thake okhan theke nebe, noile dataset/train theke
SOURCE_DIR = "dataset/test" if os.path.exists("dataset/test") and os.listdir("dataset/test") else "dataset/train"
OUT_DIR = "dataset/test_100"
TOTAL_IMAGES = 100

os.makedirs(OUT_DIR, exist_ok=True)
for old in glob.glob(os.path.join(OUT_DIR, "*")):
    os.remove(old)

classes = sorted([d for d in os.listdir(SOURCE_DIR) if os.path.isdir(os.path.join(SOURCE_DIR, d))])
per_class = TOTAL_IMAGES // len(classes)

selected = []
for cls in classes:
    cls_path = os.path.join(SOURCE_DIR, cls)
    imgs = [f for f in os.listdir(cls_path) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    random.shuffle(imgs)
    for img in imgs[:per_class]:
        selected.append((os.path.join(cls_path, img), cls))

# Fill remainder if TOTAL_IMAGES not evenly divisible
if len(selected) < TOTAL_IMAGES:
    for cls in classes:
        if len(selected) >= TOTAL_IMAGES:
            break
        cls_path = os.path.join(SOURCE_DIR, cls)
        imgs = [f for f in os.listdir(cls_path) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        if len(imgs) > per_class:
            selected.append((os.path.join(cls_path, imgs[per_class]), cls))

random.shuffle(selected)

with open("dataset/test_100_ground_truth.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "true_label"])
    for idx, (src_path, label) in enumerate(selected, start=1):
        ext = os.path.splitext(src_path)[1].lower()
        new_name = f"patient_{idx:03d}{ext}"
        shutil.copy2(src_path, os.path.join(OUT_DIR, new_name))
        writer.writerow([new_name, label])

print(f"[DONE] Copied {len(selected)} mixed X-ray images into {OUT_DIR}/")
print("[DONE] Ground truth saved to dataset/test_100_ground_truth.csv")