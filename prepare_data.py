import os
import shutil
import random

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def _image_names(directory):
    if not os.path.isdir(directory):
        return []
    return sorted(
        name for name in os.listdir(directory)
        if name.lower().endswith(IMAGE_SUFFIXES)
    )


def fix_validation_split(data_root="data", val_ratio=0.2, seed=42):
    """
    Kaggle's pneumonia dataset has a tiny validation set (16 images).
    Move only enough training images to reach the requested validation ratio.
    Re-running with the same ratio is idempotent and the seed makes the split
    reproducible.
    """
    train_dir = os.path.join(data_root, "train")
    val_dir   = os.path.join(data_root, "val")
    
    if not os.path.exists(train_dir):
        print(f"[error] Train directory not found at {train_dir}")
        return

    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1")

    classes = ["NORMAL", "PNEUMONIA"]
    rng = random.Random(seed)
    
    for cls in classes:
        t_cls_dir = os.path.join(train_dir, cls)
        v_cls_dir = os.path.join(val_dir, cls)
        
        if not os.path.isdir(t_cls_dir):
            print(f"[error] Class directory not found at {t_cls_dir}")
            continue

        os.makedirs(v_cls_dir, exist_ok=True)

        train_names = _image_names(t_cls_dir)
        val_names = _image_names(v_cls_dir)
        total = len(train_names) + len(val_names)
        target_val_count = round(total * val_ratio)
        num_to_move = min(
            len(train_names),
            max(0, target_val_count - len(val_names)),
        )

        print(
            f"[data] {cls}: train={len(train_names)}, val={len(val_names)}; "
            f"moving {num_to_move} image(s)."
        )

        to_move = rng.sample(train_names, num_to_move)
        
        for f in to_move:
            src = os.path.join(t_cls_dir, f)
            dst = os.path.join(v_cls_dir, f)
            shutil.move(src, dst)
            
    print("[done] Validation split corrected.")

if __name__ == "__main__":
    fix_validation_split()
