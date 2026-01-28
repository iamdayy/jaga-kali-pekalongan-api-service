from fastapi import FastAPI, UploadFile, File
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import io

app = FastAPI()

# 1. Load Model Custom YOLO11n-cls (Classification)
# Model ini dilatih khusus untuk klasifikasi sampah sungai
model = YOLO("./best.pt") 
# Load FastSAM Model (Small version for speed)
# Model ini akan otomatis didownload jika belum ada
from ultralytics import FastSAM

try:
    segment_model = FastSAM('FastSAM-s.pt')
except Exception as e:
    print(f"Warning: Failed to load FastSAM: {e}")
    segment_model = None

def get_water_polygon(image_np, return_debug=False):
    """
    Mendeteksi area air menggunakan FastSAM (Segment Anything).
    Kita menggunakan prompt titik di bagian bawah tengah gambar (asumsi sungai).
    Returns: contours (list of points) atau None jika gagal.
    If return_debug is True, returns (contours, debug_data)
    """
    debug_data = {}
    
    if segment_model is None:
        print("FastSAM not loaded, returning None")
        return (None, debug_data) if return_debug else None

    try:
        height, width, _ = image_np.shape
        
        # 1. Tentukan Multi-Point Prompt (Kiri, Tengah, Kanan)
        # Asumsi sungai memenuhi lebar bawah gambar
        # Points format: list of [x, y]
        prompt_points = [
            [int(width * 0.2), int(height * 0.85)], # Kiri Bawah
            [int(width * 0.5), int(height * 0.85)], # Tengah Bawah
            [int(width * 0.8), int(height * 0.85)]  # Kanan Bawah
        ]
        
        # 2. Run Inference FastSAM
        # retina_masks=True agar mask resolusi penuh
        results = segment_model(image_np, device='cpu', retina_masks=True, verbose=False)
        
        # 3. Prompting Process (Multi-Point Union)
        # Cari semua mask yang mengandung minimal SATU titik prompt
        
        final_mask = None
        
        if results and results[0].masks:
            masks = results[0].masks.data.cpu().numpy() # (N, H, W)
            
            valid_masks = []
            
            for mask in masks:
                # Cek apakah mask ini mengandung salah satu titik prompt
                is_valid = False
                for px, py in prompt_points:
                    py = min(py, height - 1)
                    px = min(px, width - 1)
                    if mask[py, px] > 0:
                        is_valid = True
                        break
                
                if is_valid:
                    valid_masks.append(mask)
            
            if valid_masks:
                # Gabungkan semua mask yang valid (Union / OR operation)
                # valid_masks is list of (H,W) arrays. 
                # Stack them -> (N, H, W). Max along axis 0 gives logical OR for 0/1 masks
                combined = np.max(np.stack(valid_masks), axis=0)
                final_mask = combined
        
        if final_mask is None:
            return (None, debug_data) if return_debug else None
            
        # 4. Konversi Mask Binary ke Polygon
        # final_mask is boolean/float. Convert to uint8 0-255
        mask_uint8 = (final_mask * 255).astype(np.uint8)
        
        if return_debug:
            debug_data['mask_sam'] = mask_uint8.copy()
            debug_data['prompt_points'] = prompt_points # Pass points to visualization
            
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return (None, debug_data) if return_debug else None
            
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Validasi luas minimal (opsional, misal 5% layar)
        if cv2.contourArea(largest_contour) < (width * height * 0.05):
             return (None, debug_data) if return_debug else None

        return (largest_contour, debug_data) if return_debug else largest_contour

    except Exception as e:
        print(f"Error FastSAM segmentation: {e}")
        return (None, debug_data) if return_debug else None

def analyze_water_color(image_np, polygon=None):
    """
    Analisis warna air.
    Jika polygon (segmentasi) ada, gunakan area itu.
    Jika tidak, fallback ke 50% bawah gambar.
    """
    height, width, _ = image_np.shape
    
    mask = None
    if polygon is not None:
        # Buat mask dari polygon
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(mask, [polygon], -1, 255, -1)
        
    if mask is not None:
        # Hitung rata-rata warna di dalam mask
        avg_color = cv2.mean(image_np, mask=mask)[:3]
    else:
        # Fallback: Ambil 50% bagian bawah gambar
        roi = image_np[int(height*0.5):, :]
        # Hitung rata-rata simple
        avg_color_per_row = np.average(roi, axis=0)
        avg_color = np.average(avg_color_per_row, axis=0)
    
    b, g, r = avg_color # BGR output from cv2.mean or avg
    
    # Konversi ke Hex
    hex_color = "#{:02x}{:02x}{:02x}".format(int(r), int(g), int(b))
    
    # Logika Kondisi (Tetap sama)
    condition = "Normal"
    if r > g+20 and r > b+20: condition = "Keruh (Kecoklatan)"
    elif g > r+20 and g > b+20: condition = "Hijau (Lumut/Alga)"
    elif b > r and b > g: condition = "Jernih"
    elif r < 60 and g < 60 and b < 60: condition = "Gelap/Hitam"
    else: condition = "Keruh (Abu-abu)"
            
    return {"hex": hex_color, "condition": condition}

@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    print("Received file:", image.filename)
    # 1. Baca Gambar
    contents = await image.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR) # Format BGR
    
    if img is None:
        return {"error": "Invalid image"}

    height, width, _ = img.shape

    # 2. Tentukan ROI Sungai (Dynamic Water Segmentation)
    river_polygon = get_water_polygon(img)
    
    # Fallback: Jika gagal segmentasi, pakai heuristik sederhana (50% bawah)
    use_fallback = river_polygon is None
    fallback_y = int(height * 0.5)

    # 3. Deteksi Objekt Sampah dengan YOLOv11s (Custom Model)
    # Model ini sekarang Detecting, bukan Classifying
    results = model(img)
    
    object_detections = []
    detected_classes = set()
    
    # Process Detection Results
    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]
            
            # Threshold Confidence
            if conf > 0.25:
                mapped_label = label.replace("_", " ").title()
                detected_classes.add(mapped_label)
                
                xyxy = box.xyxy[0].tolist()
                
                # Gunakan Box ini sebagai prompt untuk FastSAM
                polygon = []
                if segment_model:
                     try:
                        sam_results = segment_model(img, bboxes=[xyxy], device='cpu', retina_masks=True, verbose=False)
                        if sam_results and sam_results[0].masks:
                             masks = sam_results[0].masks.data.cpu().numpy()
                             mask_uint8 = (masks[0] * 255).astype(np.uint8)
                             contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                             if contours:
                                 c = max(contours, key=cv2.contourArea)
                                 epsilon = 0.005 * cv2.arcLength(c, True)
                                 approx = cv2.approxPolyDP(c, epsilon, True)
                                 polygon = approx.reshape(-1, 2).tolist()
                     except Exception as e:
                        print(f"Error seg object: {e}")

                object_detections.append({
                    "category": mapped_label,
                    "confidence": round(conf, 2),
                    "box": xyxy,
                    "polygon": polygon
                })
    
    print("Objects:", len(object_detections))

    # 4. Analisis Air
    water_info = analyze_water_color(img, river_polygon)
    
    # 5. Format Response
    suggestions = []
    
    # Masukkan info air
    suggestions.append({
        "category": f"Air: {water_info['condition']}",
        "confidence": 0.99
    })
    
    # Masukkan ringkasan sampah yang ditemukan
    if detected_classes:
        for cls in detected_classes:
             # Cari confidence tertinggi untuk kelas ini
             max_conf = max([d['confidence'] for d in object_detections if d['category'] == cls])
             suggestions.append({
                 "category": f"Sampah: {cls}",
                 "confidence": max_conf
             })
    else:
        suggestions.append({"category": "Tidak ada sampah terdeteksi", "confidence": 0})

    return {
        "suggestions": suggestions,
        "details": {
            "objects": object_detections,
            "water": water_info
        }
    }

if __name__ == "__main__":
    import uvicorn
    # Jalankan server di port 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)