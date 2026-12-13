import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from utils_edge import CLASS_NAMES, YOLOv11ONNXEngine, lightweight_image_loader


def compute_iou(box_pred, box_gt):
    """Menghitung Intersection over Union (IoU) antara kotak prediksi dan ground truth."""
    xA = max(box_pred[0], box_gt[0])
    yA = max(box_pred[1], box_gt[1])
    xB = min(box_pred[2], box_gt[2])
    yB = min(box_pred[3], box_gt[3])

    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)
    inter_area = inter_w * inter_h

    area_pred = max(0, box_pred[2] - box_pred[0]) * max(0, box_pred[3] - box_pred[1])
    area_gt = max(0, box_gt[2] - box_gt[0]) * max(0, box_gt[3] - box_gt[1])
    union_area = float(area_pred + area_gt - inter_area)

    return inter_area / union_area if union_area > 0 else 0.0


def load_ground_truth(label_path, img_w, img_h):
    """Membaca label YOLO (.txt) dan mengonversinya ke koordinat piksel [x1, y1, x2, y2]."""
    gts = []
    if not os.path.exists(label_path):
        return gts

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cid = int(parts[0])
            xc, yc, nw, nh = map(float, parts[1:])
            x1 = int((xc - nw / 2.0) * img_w)
            y1 = int((yc - nh / 2.0) * img_h)
            x2 = int((xc + nw / 2.0) * img_w)
            y2 = int((yc + nh / 2.0) * img_h)
            gts.append({"class_id": cid, "bbox": [x1, y1, x2, y2]})
    return gts


def evaluate(val_img_dir="val/images", val_lbl_dir="val/labels", iou_thresh=0.45):
    engine = YOLOv11ONNXEngine("yolov11n.onnx", conf_threshold=0.5)

    # N = 4 kelas penyakit + 1 kelas background = 5
    labels_with_bg = CLASS_NAMES + ["background"]
    n_classes = len(labels_with_bg)
    bg_idx = n_classes - 1
    conf_matrix = np.zeros((n_classes, n_classes), dtype=int)

    for fname, img in lightweight_image_loader(val_img_dir):
        h, w = img.shape[:2]
        stem = os.path.splitext(fname)[0]
        lbl_path = os.path.join(val_lbl_dir, f"{stem}.txt")

        gts = load_ground_truth(lbl_path, w, h)
        preds = engine.predict(img)
        matched_gt = set()

        for pred in preds:
            best_iou = 0.0
            best_gt_idx = -1

            for idx, gt in enumerate(gts):
                if idx in matched_gt:
                    continue
                iou = compute_iou(pred["bbox"], gt["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = idx

            if best_iou > iou_thresh and best_gt_idx != -1:
                matched_gt.add(best_gt_idx)
                true_cid = gts[best_gt_idx]["class_id"]
                pred_cid = pred["class_id"]
                conf_matrix[true_cid, pred_cid] += 1
            else:
                # False Positive (deteksi tanpa ground truth yang cocok)
                conf_matrix[bg_idx, pred["class_id"]] += 1

        # Ground truth yang tidak terdeteksi masuk sebagai False Negative (background)
        for idx, gt in enumerate(gts):
            if idx not in matched_gt:
                conf_matrix[gt["class_id"], bg_idx] += 1

    print("\n=== HASIL EVALUASI MODEL (IoU > 0.45, Conf > 0.5) ===")
    for i, cname in enumerate(CLASS_NAMES):
        tp = conf_matrix[i, i]
        fp = conf_matrix[:, i].sum() - tp
        fn = conf_matrix[i, :].sum() - tp
        print(f"{cname:15s} | TP: {tp:4d} | FP: {fp:4d} | FN: {fn:4d}")

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        conf_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels_with_bg,
        yticklabels=labels_with_bg,
    )
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.title("Confusion Matrix YOLOv11n - Penyakit Daun Pisang (IoU > 0.45)")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("\nGrafik Confusion Matrix disimpan ke: confusion_matrix.png")


if __name__ == "__main__":
    evaluate()