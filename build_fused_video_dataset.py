import os
import cv2
import argparse
import shutil
import numpy as np

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        required=True,
        help="",
    )
    return ap.parse_args()


def fuse_pair(rgb_path, ir_path):
    #loads rgb and ir images and returns 3 channel fused image
    rgb = cv2.imread(rgb_path)  #rgb 3 channel
    ir = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)  #1 channel ir

    if rgb is None or ir is None:
        return None

    #resizes ir if different
    if ir.shape[:2] != rgb.shape[:2]:
        ir = cv2.resize(ir, (rgb.shape[1], rgb.shape[0]))

    #applies inferno to get ir to 33 channels
    ir_norm = cv2.normalize(ir, None, 0, 255, cv2.NORM_MINMAX)
    ir_color = cv2.applyColorMap(ir_norm.astype(np.uint8), cv2.COLORMAP_INFERNO)

    #50/50 blend between RGB and colorized IR
    fused = cv2.addWeighted(rgb, 0.5, ir_color, 0.5, 0.0)
    return fused


def process_split(
    rgb_img_dir,
    ir_img_dir,
    ir_lbl_dir,
    fused_img_dir,
    fused_lbl_dir,
    split_name,
):
    #pairs by sorted order of the video images
    rgb_files = sorted([f for f in os.listdir(rgb_img_dir) if f.lower().endswith(".jpg")])
    ir_files = sorted([f for f in os.listdir(ir_img_dir) if f.lower().endswith(".jpg")])

    n_pairs = min(len(rgb_files), len(ir_files))
    print(f"{split_name}: found {len(rgb_files)} RGB and {len(ir_files)} IR images, pairing first {n_pairs}.")

    count = 0
    for i in range(n_pairs):
        rgb_fn = rgb_files[i]
        ir_fn = ir_files[i]

        rgb_path = os.path.join(rgb_img_dir, rgb_fn)
        ir_path = os.path.join(ir_img_dir, ir_fn)

        #gets ir labels, this convention sucks
        ir_base = os.path.splitext(ir_fn)[0]
        lbl_name = ir_base + ".txt"
        lbl_src = os.path.join(ir_lbl_dir, lbl_name)

        if not os.path.exists(lbl_src):
            continue

        fused = fuse_pair(rgb_path, ir_path)
        if fused is None:
            continue

        #save fused image
        fused_img_path = os.path.join(fused_img_dir, ir_fn)
        cv2.imwrite(fused_img_path, fused)

        fused_lbl_path = os.path.join(fused_lbl_dir, lbl_name)
        shutil.copy2(lbl_src, fused_lbl_path)

        count += 1

    print(f"{split_name}: wrote {count} fused images and labels.")


def main():
    args = parse_args()
    root = args.root

    rgb_train_img_dir = os.path.join(root, "video_rgb_split", "train", "images")
    rgb_val_img_dir = os.path.join(root, "video_rgb_split", "val", "images")

    ir_train_img_dir = os.path.join(root, "video_thermal_split", "train", "images")
    ir_val_img_dir = os.path.join(root, "video_thermal_split", "val", "images")

    ir_train_lbl_dir = os.path.join(root, "video_thermal_split", "train", "labels")
    ir_val_lbl_dir = os.path.join(root, "video_thermal_split", "val", "labels")

    fused_train_img_dir = os.path.join(root, "video_fused_split", "train", "images")
    fused_train_lbl_dir = os.path.join(root, "video_fused_split", "train", "labels")
    fused_val_img_dir = os.path.join(root, "video_fused_split", "val", "images")
    fused_val_lbl_dir = os.path.join(root, "video_fused_split", "val", "labels")

    for d in [
        fused_train_img_dir,
        fused_train_lbl_dir,
        fused_val_img_dir,
        fused_val_lbl_dir,
    ]:
        os.makedirs(d, exist_ok=True)

    print("Processing TRAIN split...")
    process_split(
        rgb_train_img_dir,
        ir_train_img_dir,
        ir_train_lbl_dir,
        fused_train_img_dir,
        fused_train_lbl_dir,
        "TRAIN",
    )
    print("Processing VAL split...")
    process_split(
        rgb_val_img_dir,
        ir_val_img_dir,
        ir_val_lbl_dir,
        fused_val_img_dir,
        fused_val_lbl_dir,
        "VAL",
    )
    print("Done building fused video dataset.")
if __name__ == "__main__":
    main()
