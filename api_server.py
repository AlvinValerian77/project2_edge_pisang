import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from utils_edge import YOLOv11ONNXEngine

app = FastAPI(
    title="Banana Leaf Disease Detection API (YOLOv11n Edge)",
    description="Backend API untuk deteksi penyakit daun pisang menggunakan ONNX Runtime",
    version="1.0.0",
)

engine = YOLOv11ONNXEngine(model_path="yolov11n.onnx", conf_threshold=0.5)


@app.get("/")
def health_check():
    return {"status": "online", "model": "yolov11n.onnx"}


@app.post("/predict")
async def predict_disease(file: UploadFile = File(...)):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    image_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if image_bgr is None:
        raise HTTPException(status_code=400, detail="File gambar tidak valid.")

    detections = engine.predict(image_bgr)
    return {
        "filename": file.filename,
        "total_detections": len(detections),
        "detections": detections,
    }


if __name__ == "__main__":
    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=False)