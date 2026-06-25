import cv2
import os
import glob
from ultralytics import YOLO

def test_yolov11_custom(model_path, input_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Output folder created: {output_folder}")

    # 1. CLASS MAPPING & CUSTOM COLORS (BGR format)
    class_info = {
        0: {"name": "Deformation", "color": (0, 255, 255)},   # Yellow
        1: {"name": "Misalignment", "color": (255, 0, 0)},    # Blue
        2: {"name": "Obstacle", "color": (0, 255, 0)},        # Green
        3: {"name": "Rupture", "color": (0, 0, 255)}          # Red
    }

    # Font settings
    font_style = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    font_thickness = 3

    print(f"Loading YOLOv11 model from: {model_path}")
    model = YOLO(model_path)
    print("Model YOLOv11 loaded successfully!\n")

    image_paths = glob.glob(os.path.join(input_folder, "*.jpg"))
    print(f"Found {len(image_paths)} images. Starting inference...")

    for img_path in image_paths:
        img = cv2.imread(img_path)
        if img is None: continue

        # 2. RUN PREDICTION (Max 3 boxes, conf 40%)
        results = model.predict(img_path, conf=0.10, max_det=3, verbose=False)
        boxes = results[0].boxes 

        # 3. NORMAL LOGIC
        if len(boxes) == 0:
            text = "Normal"
            (tw, th), _ = cv2.getTextSize(text, font_style, font_scale, font_thickness)
            cv2.rectangle(img, (20, 50 - th - 10), (20 + tw + 10, 50 + 10), (0, 0, 0), -1)
            cv2.putText(img, text, (25, 50), font_style, font_scale, (255, 255, 255), font_thickness)
            print(f"Processed: {os.path.basename(img_path)} | Result: Normal")
        
        # 4. DEFECT LOGIC (Cari Majoriti & Confidence Tinggi)
        else:
            class_counts = {}
            class_max_conf = {}

            # Langkah 4a: Analisis semua kotak untuk cari kelas paling dominan
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                
                # Kira jumlah kelas ini
                class_counts[cls_id] = class_counts.get(cls_id, 0) + 1
                
                # Simpan confidence paling tinggi untuk kelas ini
                if cls_id not in class_max_conf or conf > class_max_conf[cls_id]:
                    class_max_conf[cls_id] = conf

                # LUKIS BOUNDING BOX SAHAJA (Tanpa tulisan di kotak)
                x1, y1, x2, y2 = map(int, box.xyxy[0]) 
                box_color = class_info.get(cls_id, {"color": (255, 255, 255)})["color"]
                cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 3)

            # Langkah 4b: Pilih "Winning Class" (Label Utama)
            best_cls = None
            max_count = -1
            best_conf = -1

            for cls_id, count in class_counts.items():
                if count > max_count:
                    max_count = count
                    best_cls = cls_id
                    best_conf = class_max_conf[cls_id]
                elif count == max_count: # TIE-BREAKER
                    if class_max_conf[cls_id] > best_conf:
                        best_cls = cls_id
                        best_conf = class_max_conf[cls_id]

            # Langkah 4c: Lukis SATU label di atas kiri berserta Percentage (%)
            info = class_info.get(best_cls, {"name": "Unknown", "color": (255, 255, 255)})
            
            # Convert decimal confidence kepada peratus (contoh: 0.85 -> 85%)
            percentage = int(best_conf * 100)
            main_label_text = f"{info['name']} {percentage}%"
            main_label_color = info["color"]

            (tw, th), _ = cv2.getTextSize(main_label_text, font_style, font_scale, font_thickness)
            cv2.rectangle(img, (20, 50 - th - 10), (20 + tw + 10, 50 + 10), (0, 0, 0), -1)
            cv2.putText(img, main_label_text, (25, 50), font_style, font_scale, main_label_color, font_thickness)

            print(f"Processed: {os.path.basename(img_path)} | Main Defect: {main_label_text} (from {len(boxes)} boxes)")

        # 5. SAVE OUTPUT
        base_name = os.path.basename(img_path)
        save_path = os.path.join(output_folder, f"pred_{base_name}")
        cv2.imwrite(save_path, img)

    print("\nAll custom testing for YOLOv11 complete! Please check your output folder.")

# ==========================================
# PATH CONFIGURATION
# ==========================================
model_file = r"C:\Users\hatim\Desktop\FYP-File\3.Artificial Intelligence\2.Deep Learning\2.YOLOv11\weights\best.pt"
input_dir = r"C:\Users\hatim\Desktop\FYP-File\2.Camera\1.images\Real Images\Dark Environment"
output_dir = r"C:\Users\hatim\Desktop\FYP-File\0.best-result\4.result_YOLOv11\predict_images\Dark Environment"

# BAHAGIAN PALING PENTING UNTUK RUN SCRIPT
if __name__ == "__main__":
    test_yolov11_custom(model_file, input_dir, output_dir)