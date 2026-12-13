import os
import cv2
import numpy as np
import onnxruntime as ort

CLASS_NAMES = ["cordana", "healthy", "pestalotiopsis", "sigatoka"]


def lightweight_image_loader(folder_path):
    """
    Tahap 1: Lightweight Data Ingestion menggunakan OpenCV dan Python generator (yield)
    agar gambar dimuat satu per satu ke RAM dan mencegah Out-of-Memory (OOM).
    """
    valid_ext = (".jpg", ".jpeg", ".png")
    for fname in sorted(os.listdir(folder_path)):
        if fname.lower().endswith(valid_ext):
            img_path = os.path.join(folder_path, fname)
            img = cv2.imread(img_path)
            if img is not None:
                yield fname, img


def preprocess_edge(image_bgr, input_size=640):
    """
    Tahap 2: Edge-Optimized Preprocessing
    - Resize cepat menggunakan cv2.INTER_LINEAR
    - Konversi warna BGR -> RGB
    - Transposisi (H, W, C) -> (1, C, H, W)
    - Normalisasi in-place rentang 0-255 -> 0.0-1.0
    """
    orig_h, orig_w = image_bgr.shape[:2]

    resized = cv2.resize(
        image_bgr, (input_size, input_size), interpolation=cv2.INTER_LINEAR
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    # Transposisi ke format tensor NCHW dan tipe float32
    tensor = np.transpose(rgb, (2, 0, 1)).astype(np.float32)
    tensor = np.expand_dims(tensor, axis=0)

    # In-place division untuk menghemat alokasi memori baru
    tensor /= 255.0

    return tensor, (orig_w, orig_h)


class YOLOv11ONNXEngine:
    """
    Tahap 3: Engine Inferensi ONNX Runtime untuk YOLOv11n.
    """

    def __init__(self, model_path="yolov11n.onnx", conf_threshold=0.5, iou_nms=0.45):
        self.conf_threshold = conf_threshold
        self.iou_nms = iou_nms
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, image_bgr):
        tensor, (orig_w, orig_h) = preprocess_edge(image_bgr, input_size=640)
        outputs = self.session.run(None, {self.input_name: tensor})

        # Output YOLOv11 ONNX berbentuk (1, 4 + num_classes, 8400) -> ubah ke (8400, 8)
        predictions = np.squeeze(outputs[0]).T

        boxes = []
        confidences = []
        class_ids = []

        scale_x = orig_w / 640.0
        scale_y = orig_h / 640.0

        for row in predictions:
            class_scores = row[4:]
            class_id = int(np.argmax(class_scores))
            confidence = float(class_scores[class_id])

            if confidence > self.conf_threshold:
                cx, cy, w, h = row[:4]
                x1 = int((cx - w / 2.0) * scale_x)
                y1 = int((cy - h / 2.0) * scale_y)
                box_w = int(w * scale_x)
                box_h = int(h * scale_y)

                boxes.append([x1, y1, box_w, box_h])
                confidences.append(confidence)
                class_ids.append(class_id)

        results = []
        if boxes:
            indices = cv2.dnn.NMSBoxes(
                boxes, confidences, self.conf_threshold, self.iou_nms
            )
            for idx in indices.flatten():
                x, y, bw, bh = boxes[idx]
                x1 = max(0, x)
                y1 = max(0, y)
                x2 = min(orig_w, x + bw)
                y2 = min(orig_h, y + bh)

                cid = class_ids[idx]
                results.append(
                    {
                        "class_id": cid,
                        "class_name": CLASS_NAMES[cid],
                        "confidence": round(confidences[idx], 4),
                        "bbox": [x1, y1, x2, y2],
                    }
                )

        return results