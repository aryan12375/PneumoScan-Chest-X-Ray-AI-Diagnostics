import os
import shutil
import random

def fix_validation_split(data_root="data", val_ratio=0.2):
    """
    Kaggle's pneumonia dataset has a tiny validation set (16 images).
    This script moves a portion of the training set to validation.
    """
    train_dir = os.path.join(data_root, "train")
    val_dir   = os.path.join(data_root, "val")
    
    if not os.path.exists(train_dir):
        print(f"[error] Train directory not found at {train_dir}")
        return

    classes = ["NORMAL", "PNEUMONIA"]
    
    for cls in classes:
        t_cls_dir = os.path.join(train_dir, cls)
        v_cls_dir = os.path.join(val_dir, cls)
        
        os.makedirs(v_cls_dir, exist_ok=True)
        
        fnames = [f for f in os.listdir(t_cls_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        num_to_move = int(len(fnames) * val_ratio)
        
        print(f"[data] {cls}: Found {len(fnames)} training images. Moving {num_to_move} to validation...")
        
        to_move = random.sample(fnames, num_to_move)
        
        for f in to_move:
            src = os.path.join(t_cls_dir, f)
            dst = os.path.join(v_cls_dir, f)
            shutil.move(src, dst)
            
    print("[done] Validation split corrected.")

if __name__ == "__main__":
    fix_validation_split()
