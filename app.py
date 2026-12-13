import cv2
import numpy as np
import requests
import streamlit as st

API_URL = "http://localhost:8000/predict"

CLASS_COLORS = {
    "cordana": (0, 165, 255),        # Oranye
    "healthy": (0, 200, 0),          # Hijau
    "pestalotiopsis": (0, 0, 255),   # Merah
    "sigatoka": (255, 0, 255),       # Ungu
}

st.set_page_config(page_title="Deteksi Penyakit Daun Pisang", layout="wide")
st.title("Deteksi Penyakit Daun Pisang (End-to-End Edge AI - YOLOv11n)")
st.write("Unggah citra daun pisang untuk mendeteksi ROI penyakit melalui FastAPI & ONNX Runtime.")

uploaded_file = st.file_uploader("Pilih gambar daun pisang (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    np_img = np.frombuffer(file_bytes, np.uint8)
    img_bgr = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Citra Asli")
        st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    if st.button("Jalankan Deteksi Penyakit", type="primary"):
        with st.spinner("Mengirim gambar ke FastAPI Backend..."):
            try:
                files = {"file": (uploaded_file.name, file_bytes, uploaded_file.type)}
                response = requests.post(API_URL, files=files, timeout=15)
                response.raise_for_status()
                data = response.json()

                annotated = img_bgr.copy()
                detections = data.get("detections", [])

                for det in detections:
                    x1, y1, x2, y2 = det["bbox"]
                    cname = det["class_name"]
                    conf = det["confidence"]
                    color = CLASS_COLORS.get(cname, (255, 255, 0))

                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
                    label = f"{cname} ({conf:.2f})"
                    cv2.putText(
                        annotated,
                        label,
                        (x1, max(25, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2,
                    )

                with col2:
                    st.subheader("Hasil Deteksi ROI")
                    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

                st.subheader("Result Summary")
                if detections:
                    for i, det in enumerate(detections, start=1):
                        st.write(
                            f"**{i}. Kelas:** `{det['class_name']}` | "
                            f"**Confidence:** `{det['confidence']:.2%}` | "
                            f"**Koordinat ROI:** `{det['bbox']}`"
                        )
                else:
                    st.info("Tidak ada objek daun terdeteksi di atas ambang batas Confidence Score 0.5.")

            except requests.exceptions.ConnectionError:
                st.error("Gagal terhubung ke FastAPI. Pastikan `python api_server.py` sudah berjalan di Terminal 1.")