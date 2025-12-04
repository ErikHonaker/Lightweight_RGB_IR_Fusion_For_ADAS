import os
import argparse
import numpy as np
from ultralytics import YOLO

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True,
                    help="")
    ap.add_argument("--rgb-weights", required=True,
                    help="")
    ap.add_argument("--ir-weights", required=True,
                    help="")
    ap.add_argument("--max-images", type=int, default=500,
                    help="")
    ap.add_argument("--conf-thres", type=float, default=0.25,
                    help="")
    ap.add_argument("--iou-match", type=float, default=0.5,
                    help="")
    ap.add_argument("--w-rgb", type=float, default=0.5,
                    help="")
    ap.add_argument("--w-ir", type=float, default=0.5,
                    help="")
    return ap.parse_args()


def box_iou(box1, box2):
    #define iou between two detection boxes
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    a1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    a2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = a1 + a2 - inter
    if union <= 0:
        return 0.0
    return inter/union


def evaluate_predictions(pred_boxes, pred_cls, gt_boxes, gt_cls, iou_thr=0.5):
    #greedy matching of prediction to the GT label
    if gt_boxes.shape[0] == 0:
        return 0, 0, 0

    used_pred = set()
    tp = 0
    fp = 0
    fn = 0

    #matches GT to best prediction
    for gi in range(gt_boxes.shape[0]):
        best_iou = 0.0
        best_pi = -1
        for pi in range(pred_boxes.shape[0]):
            if pi in used_pred:
                continue

            if pred_cls[pi] != gt_cls[gi]:
                continue

            iou = box_iou(pred_boxes[pi], gt_boxes[gi])
            if iou > best_iou:
                best_iou = iou
                best_pi = pi

        if best_pi >= 0and best_iou >= iou_thr:
            tp += 1
            used_pred.add(best_pi)

        else:
            fn += 1

    #fp is for any prediction that does not have a match
    fp = pred_boxes.shape[0] - len(used_pred)
    return tp, fp, fn

def load_gt_yolo_txt(label_path):
    #loads yolo info from text file
    if not os.path.exists(label_path):
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)

    with open(label_path, "r") as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]

    if len(lines) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)

    boxes = []
    classes = []
    for ln in lines:
        parts = ln.split()
        if len(parts) < 5:
            continue
        cls = int(parts[0])
        cx, cy, w, h = map(float, parts[1:5])
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0
        boxes.append([x1, y1, x2, y2])
        classes.append(cls)

    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)

    return np.array(boxes, dtype=np.float32), np.array(classes, dtype=np.int32)

def convert_to_useful_boxes(result):
    #easy method to convert the yolo into actual boxes
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return (np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.int32),
                np.zeros((0,), dtype=np.float32))

    xyxy = boxes.xyxy.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    conf = boxes.conf.cpu().numpy().astype(float)

    h, w = result.orig_shape
    xyxy_norm = xyxy.copy()
    xyxy_norm[:, [0, 2]] /= float(w)
    xyxy_norm[:, [1, 3]] /= float(h)

    return xyxy_norm.astype(np.float32), cls, conf


def fuse_detections(rgb_boxes, rgb_cls, rgb_conf,
                    ir_boxes, ir_cls, ir_conf,
                    w_rgb=0.5, w_ir=0.5, iou_merge=0.5):
    #actual fusion logic
    #fuses images and performed weighted average
    used_rgb = set()
    used_ir = set()
    fused_boxes = []
    fused_cls = []
    fused_conf = []
    #gets iou and merges
    for ri in range(rgb_boxes.shape[0]):
        best_iou = 0.0
        best_ii = -1
        for ii in range(ir_boxes.shape[0]):
            if ir_cls[ii] != rgb_cls[ri]:
                continue
            iou = box_iou(rgb_boxes[ri], ir_boxes[ii])
            if iou > best_iou:
                best_iou = iou
                best_ii = ii

        if best_ii >= 0 and best_iou >= iou_merge:
            used_rgb.add(ri)
            used_ir.add(best_ii)

            b_rgb = rgb_boxes[ri]
            b_ir = ir_boxes[best_ii]
            c_rgb = rgb_conf[ri]
            c_ir = ir_conf[best_ii]

            #weighted average - using 0.5 for now
            w1 = w_rgb * c_rgb
            w2 = w_ir * c_ir
            if w1 + w2 <= 0:
                alpha = 0.5
            else:
                alpha = w1 / (w1 + w2)

            b_fused = alpha * b_rgb + (1.0 - alpha) * b_ir

            #estimating confidence here
            conf_fused = (w_rgb * c_rgb + w_ir * c_ir) / (w_rgb + w_ir)

            fused_boxes.append(b_fused.tolist())
            fused_cls.append(int(rgb_cls[ri]))
            fused_conf.append(float(conf_fused))

    #adds rgb only detections
    for ri in range(rgb_boxes.shape[0]):
        if ri in used_rgb:
            continue
        fused_boxes.append(rgb_boxes[ri].tolist())
        fused_cls.append(int(rgb_cls[ri]))
        fused_conf.append(float(rgb_conf[ri]))

    #add IR detections
    for ii in range(ir_boxes.shape[0]):
        if ii in used_ir:
            continue
        fused_boxes.append(ir_boxes[ii].tolist())
        fused_cls.append(int(ir_cls[ii]))
        fused_conf.append(float(ir_conf[ii]))

    if len(fused_boxes) == 0:
        return (np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.int32),
                np.zeros((0,), dtype=np.float32))

    return (np.array(fused_boxes, dtype=np.float32),
            np.array(fused_cls, dtype=np.int32),
            np.array(fused_conf, dtype=np.float32))

def main():
    args = parse_args()
    root = args.root
    rgb_val_dir = os.path.join(root, "video_rgb_split", "val", "images")
    ir_val_dir  = os.path.join(root, "video_thermal_split", "val", "images")
    ir_lbl_dir  = os.path.join(root, "video_thermal_split", "val", "labels")

    rgb_files = sorted([f for f in os.listdir(rgb_val_dir)
                        if f.lower().endswith((".jpg", ".png", ".jpeg"))])
    ir_files = sorted([f for f in os.listdir(ir_val_dir)
                       if f.lower().endswith((".jpg", ".png", ".jpeg"))])

    n = min(len(rgb_files), len(ir_files))
    print(f"found {len(rgb_files)} RGB val frames and {len(ir_files)} IR val frames")

    pairs = []
    for i in range(n):
        rgb_fn = rgb_files[i]
        ir_fn  = ir_files[i]

        rgb_path = os.path.join(rgb_val_dir, rgb_fn)
        ir_path  = os.path.join(ir_val_dir,  ir_fn)

        ir_base = os.path.splitext(ir_fn)[0]
        lbl_path = os.path.join(ir_lbl_dir, ir_base + ".txt")

        if not os.path.exists(lbl_path):
            continue  #need ground truth labels to eval

        pairs.append((rgb_path, ir_path, lbl_path))

    if len(pairs) == 0:
        print("no image pairs found")
        return

    if args.max_images > 0:
        pairs = pairs[:args.max_images]

    print(f"Evaluating on {len(pairs)} paired val frames")

    print("loading modelss")
    rgb_model = YOLO(args.rgb_weights)
    ir_model  = YOLO(args.ir_weights)

    #counters
    tp_rgb = fp_rgb = fn_rgb = 0
    tp_ir  = fp_ir  = fn_ir  = 0
    tp_fus = fp_fus = fn_fus = 0

    n_eval_frames = 0

    for idx, (rgb_path, ir_path, lbl_path) in enumerate(pairs):
        #ground truth boxes
        gt_boxes, gt_cls = load_gt_yolo_txt(lbl_path)
        if gt_boxes.shape[0] == 0:
            continue

        #rgb prediction on image
        rgb_results = rgb_model.predict(
            source=rgb_path,
            conf=args.conf_thres,
            iou=0.7,
            imgsz=640,
            verbose=False
        )
        rgb_boxes, rgb_cls, rgb_conf = convert_to_useful_boxes(rgb_results[0])

        #ir prediction on image
        ir_results = ir_model.predict(
            source=ir_path,
            conf=args.conf_thres,
            iou=0.7,
            imgsz=640,
            verbose=False
        )
        ir_boxes, ir_cls, ir_conf = convert_to_useful_boxes(ir_results[0])

        #late fusion technique
        fus_boxes, fus_cls, fus_conf = fuse_detections(
            rgb_boxes, rgb_cls, rgb_conf,
            ir_boxes,  ir_cls,  ir_conf,
            w_rgb=args.w_rgb,
            w_ir=args.w_ir,
            iou_merge=0.5
        )

        # Evaluate each
        r_tp, r_fp, r_fn = evaluate_predictions(rgb_boxes, rgb_cls, gt_boxes, gt_cls, iou_thr=args.iou_match)
        i_tp, i_fp, i_fn = evaluate_predictions(ir_boxes,  ir_cls,  gt_boxes, gt_cls, iou_thr=args.iou_match)
        f_tp, f_fp, f_fn = evaluate_predictions(fus_boxes, fus_cls, gt_boxes, gt_cls, iou_thr=args.iou_match)

        tp_rgb += r_tp; fp_rgb += r_fp; fn_rgb += r_fn
        tp_ir  += i_tp; fp_ir  += i_fp; fn_ir  += i_fn
        tp_fus += f_tp; fp_fus += f_fp; fn_fus += f_fn

        n_eval_frames += 1

    if n_eval_frames == 0:
        print("no eval frames found")
        return

    def compute_prf(tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        return p, r, f1

    p_rgb, r_rgb, f_rgb = compute_prf(tp_rgb, fp_rgb, fn_rgb)
    p_ir,  r_ir,  f_ir  = compute_prf(tp_ir,  fp_ir,  fn_ir)
    p_fus, r_fus, f_fus = compute_prf(tp_fus, fp_fus, fn_fus)

    print()
    print("==== Late Fusion Evaluation (VAL split, IR GT) ====")
    print(f"Frames evaluated: {n_eval_frames}")
    print(f"RGB-only   : Precision={p_rgb:.3f}, Recall={r_rgb:.3f}, F1={f_rgb:.3f}")
    print(f"IR-only    : Precision={p_ir:.3f}, Recall={r_ir:.3f}, F1={f_ir:.3f}")
    print(f"Late fusion: Precision={p_fus:.3f}, Recall={r_fus:.3f}, F1={f_fus:.3f}")
    print("===============================================")

if __name__ == "__main__":
    main()
