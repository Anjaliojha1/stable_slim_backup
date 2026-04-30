import os
import shutil

# Path to TinyImageNet val folder
VAL_DIR = "dataset/val"
IMG_DIR = os.path.join(VAL_DIR, "images")
ANNOT_FILE = os.path.join(VAL_DIR, "val_annotations.txt")

def fix_val_structure():
    print("[INFO] Fixing TinyImageNet validation structure...")

    # Check required files
    if not os.path.exists(ANNOT_FILE):
        print("[ERROR] val_annotations.txt not found!")
        return

    if not os.path.exists(IMG_DIR):
        print("[WARNING] images folder not found. Maybe already fixed?")
        return

    # Read annotation file
    with open(ANNOT_FILE, "r") as f:
        lines = f.readlines()

    print(f"[INFO] Found {len(lines)} validation entries")

    moved_count = 0

    for line in lines:
        parts = line.strip().split("\t")
        img_name = parts[0]
        class_name = parts[1]

        class_dir = os.path.join(VAL_DIR, class_name)
        os.makedirs(class_dir, exist_ok=True)

        src_path = os.path.join(IMG_DIR, img_name)
        dst_path = os.path.join(class_dir, img_name)

        # Move only if exists and not already moved
        if os.path.exists(src_path) and not os.path.exists(dst_path):
            shutil.move(src_path, dst_path)
            moved_count += 1

    print(f"[INFO] Moved {moved_count} images into class folders")

    # Try deleting images folder safely
    try:
        if os.path.exists(IMG_DIR) and len(os.listdir(IMG_DIR)) == 0:
            shutil.rmtree(IMG_DIR)
            print("[INFO] Removed empty 'images' folder")
        else:
            print("[INFO] 'images' folder not empty or already removed — skipping delete")
    except Exception as e:
        print("[WARNING] Could not delete images folder:", e)

    print("[SUCCESS] Validation set is now properly structured!")

if __name__ == "__main__":
    fix_val_structure()