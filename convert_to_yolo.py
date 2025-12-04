import os
import json
import argparse

#mapping flir coco to yolo images categories
CAT_ID_TO_IDX = {
    1: 0,   # person
    2: 1,   # bike
    3: 2,   # car
    4: 3,   # motor
    6: 4,   # bus
    7: 5,   # train
    8: 6,   # truck
    10: 7,  # light
    11: 8,  # hydrant
    12: 9,  # sign
    17: 10, # dog
    37: 11, # skateboard
    73: 12, # stroller
    77: 13, # scooter
    79: 14  # other vehicle
}

def convert_split(root, split_name):
    #takes the root path and finds the images and labels folders to perform the conversion
    split_dir = os.path.join(root, split_name)
    ann_path  = os.path.join(split_dir, "coco.json")
    labels_dir = os.path.join(split_dir, "labels")
    os.makedirs(labels_dir, exist_ok=True)

    print(f"Converting {ann_path} now")

    with open(ann_path, "r") as f:
        coco = json.load(f)

    #maps images to the information
    images = {im["id"]: im for im in coco["images"]}

    #group annotations
    anns_by_img = {}
    for ann in coco["annotations"]:
        img_id = ann["image_id"]
        cat_id = ann["category_id"]
        if cat_id not in CAT_ID_TO_IDX:
            continue
        if ann.get("iscrowd", False):
            continue
        anns_by_img.setdefault(img_id, []).append(ann)

    num_files = 0
    for img_id, im in images.items():
        file_name = im["file_name"]
        base_name = os.path.splitext(os.path.basename(file_name))[0]
        h = im["height"]
        w = im["width"]

        label_path = os.path.join(labels_dir, base_name + ".txt")
        lines = []
        for ann in anns_by_img.get(img_id, []):
            x, y, bw, bh = ann["bbox"] #gest cords
            cx = x + bw / 2.0
            cy = y + bh / 2.0

            cx /= w
            cy /= h
            bw /= w
            bh /= h

            cls_idx = CAT_ID_TO_IDX[ann["category_id"]]
            lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        with open(label_path, "w") as lf:
            lf.write("\n".join(lines))
        num_files += 1

    print(f"Written {num_files} label files to {labels_dir}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root",
                    required=True,
                    help="")
    args = ap.parse_args()

    #data directories
    convert_split(args.root, "images_rgb_train")
    convert_split(args.root, "images_rgb_val")
    convert_split(args.root, "images_thermal_train")
    convert_split(args.root, "images_thermal_val")

    convert_split(args.root, "video_rgb_test")
    convert_split(args.root, "video_thermal_test")
