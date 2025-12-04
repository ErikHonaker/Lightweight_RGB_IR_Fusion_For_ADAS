# build_video_splits_seq.py
import os
import argparse
import random
import shutil

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        required=True,
        help=""
    )
    ap.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help=""
    )
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()

def main():
    args = parse_args()
    random.seed(args.seed)
    root = args.root

    rgb_dir = os.path.join(root, "video_rgb_test", "data")
    ir_dir  = os.path.join(root, "video_thermal_test", "data")
    ir_lbl_dir = os.path.join(root, "video_thermal_test", "labels")

    print("RGB test images:", rgb_dir)
    print("IR test images:", ir_dir)
    print("IR test labels:", ir_lbl_dir)

    #need to define the slpit directories
    rgb_train_img = os.path.join(root, "video_rgb_split", "train", "images")
    rgb_train_lbl = os.path.join(root, "video_rgb_split", "train", "labels")
    rgb_val_img   = os.path.join(root, "video_rgb_split", "val", "images")
    rgb_val_lbl   = os.path.join(root, "video_rgb_split", "val", "labels")

    ir_train_img = os.path.join(root, "video_thermal_split", "train", "images")
    ir_train_lbl = os.path.join(root, "video_thermal_split", "train", "labels")
    ir_val_img   = os.path.join(root, "video_thermal_split", "val", "images")
    ir_val_lbl   = os.path.join(root, "video_thermal_split", "val", "labels")

    for d in [
        rgb_train_img, rgb_train_lbl, rgb_val_img, rgb_val_lbl,
        ir_train_img, ir_train_lbl, ir_val_img, ir_val_lbl
    ]:
        os.makedirs(d, exist_ok=True)

    #finds the rgb and ir images
    rgb_files = sorted(
        [f for f in os.listdir(rgb_dir) if f.lower().endswith(".jpg")]
    )
    ir_files = sorted(
        [f for f in os.listdir(ir_dir) if f.lower().endswith(".jpg")]
    )
    #checkl
    print(f"Found {len(rgb_files)} RGB frames {len(ir_files)} IR frames")

    # Pair up by index, but require an IR label file to exist
    pairs = []
    n = min(len(rgb_files), len(ir_files))
    for i in range(n):
        rgb_fn = rgb_files[i]
        ir_fn  = ir_files[i]

        rgb_path = os.path.join(rgb_dir, rgb_fn)
        ir_path  = os.path.join(ir_dir, ir_fn)

        ir_base  = os.path.splitext(ir_fn)[0]
        lbl_path = os.path.join(ir_lbl_dir, ir_base + ".txt")

        if not os.path.exists(lbl_path):
            continue

        pairs.append((rgb_path, ir_path, lbl_path))

    print(f"total valid RGB-IR pairs{len(pairs)}")

    if len(pairs) == 0:
        print("0 valid pairs found")
        return

    #shuffles pairs here
    random.shuffle(pairs)
    n_train = int(len(pairs) * args.train_ratio)
    train_pairs = pairs[:n_train]
    val_pairs   = pairs[n_train:]

    print(f"Using {len(train_pairs)} pairs for TRAIN and {len(val_pairs)} for VAL.")

    def copy_triplet(rgb_src, ir_src, lbl_src,
                     rgb_img_dst_dir, rgb_lbl_dst_dir,
                     ir_img_dst_dir, ir_lbl_dst_dir):
        rgb_name = os.path.basename(rgb_src)
        ir_name  = os.path.basename(ir_src)
        lbl_name = os.path.basename(lbl_src)

        shutil.copy2(rgb_src, os.path.join(rgb_img_dst_dir, rgb_name))
        shutil.copy2(ir_src,  os.path.join(ir_img_dst_dir, ir_name))

        #only ir truth labels, send to rgb as well
        shutil.copy2(lbl_src, os.path.join(ir_lbl_dst_dir, lbl_name))

        rgb_base = os.path.splitext(rgb_name)[0]
        rgb_lbl_dst = os.path.join(rgb_lbl_dst_dir, rgb_base + ".txt")
        shutil.copy2(lbl_src, rgb_lbl_dst)

    for rgb_src, ir_src, lbl_src in train_pairs:
        copy_triplet(rgb_src, ir_src, lbl_src,
                     rgb_train_img, rgb_train_lbl,
                     ir_train_img, ir_train_lbl)

    for rgb_src, ir_src, lbl_src in val_pairs:
        copy_triplet(rgb_src, ir_src, lbl_src,
                     rgb_val_img, rgb_val_lbl,
                     ir_val_img, ir_val_lbl)

    print("Done copying splits.")

if __name__ == "__main__":
    main()
