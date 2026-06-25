import cv2
import os
import glob
import torch
from ultralytics import YOLO

def test_yolov11_video_custom(model_path, input_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Output folder created: {output_folder}")

    # 1. CLASS MAPPING & CUSTOM COLORS
    class_info = {
        0: {"name": "Deformation", "color": (0, 255, 255)},   # Yellow
        1: {"name": "Misalignment", "color": (255, 0, 0)},    # Blue
        2: {"name": "Obstacle", "color": (0, 255, 0)},        # Green
        3: {"name": "Rupture", "color": (0, 0, 255)}          # Red
    }

    font_style = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    font_thickness = 3

    print(f"Loading YOLOv11 model from: {model_path}")
    model = YOLO(model_path)
    print("Model YOLOv11 loaded successfully!\n")

    video_paths = glob.glob(os.path.join(input_folder, "*.mp4"))
    video_paths.extend(glob.glob(os.path.join(input_folder, "*.avi")))
    
    print(f"Found {len(video_paths)} videos. Starting optimized video inference...")

    # --- SETTING FRAME SKIP ---
    FRAME_SKIP = 3  # Predict every 3 frames to save GPU memory

    for vid_path in video_paths:
        base_name = os.path.basename(vid_path)
        save_path = os.path.join(output_folder, f"pred_{base_name}")
        
        cap = cv2.VideoCapture(vid_path)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
        out = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
        
        print(f"\nProcessing: {base_name} ({total_frames} frames)")
        frame_count = 0
        last_boxes = []  # Store boxes from the previous frame

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break 
            
            frame_count += 1

            if frame_count % 30 == 0:
                print(f"  -> Processing frame {frame_count}/{total_frames}...")

            # --- FLUSH GPU CACHE (Prevent CUDA Crash) ---
            if frame_count % 150 == 0:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # --- FRAME SKIPPING LOGIC ---
            if frame_count % FRAME_SKIP == 0 or frame_count == 1:
                results = model.predict(frame, conf=0.40, max_det=3, verbose=False)
                last_boxes = results[0].boxes 

            boxes = last_boxes

            # --- NORMAL LOGIC ---
            if len(boxes) == 0:
                text = "Normal"
                (tw, th), _ = cv2.getTextSize(text, font_style, font_scale, font_thickness)
                cv2.rectangle(frame, (20, 50 - th - 10), (20 + tw + 10, 50 + 10), (0, 0, 0), -1)
                cv2.putText(frame, text, (25, 50), font_style, font_scale, (255, 255, 255), font_thickness)
            
            # --- DEFECT LOGIC ---
            else:
                class_counts = {}
                class_max_conf = {}

                for box in boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    
                    class_counts[cls_id] = class_counts.get(cls_id, 0) + 1
                    
                    if cls_id not in class_max_conf or conf > class_max_conf[cls_id]:
                        class_max_conf[cls_id] = conf

                    x1, y1, x2, y2 = map(int, box.xyxy[0]) 
                    box_color = class_info.get(cls_id, {"color": (255, 255, 255)})["color"]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)

                best_cls = None
                max_count = -1
                best_conf = -1

                for cls_id, count in class_counts.items():
                    if count > max_count:
                        max_count = count
                        best_cls = cls_id
                        best_conf = class_max_conf[cls_id]
                    elif count == max_count:
                        if class_max_conf[cls_id] > best_conf:
                            best_cls = cls_id
                            best_conf = class_max_conf[cls_id]

                info = class_info.get(best_cls, {"name": "Unknown", "color": (255, 255, 255)})
                percentage = int(best_conf * 100)
                main_label_text = f"{info['name']} {percentage}%"
                main_label_color = info["color"]

                (tw, th), _ = cv2.getTextSize(main_label_text, font_style, font_scale, font_thickness)
                cv2.rectangle(frame, (20, 50 - th - 10), (20 + tw + 10, 50 + 10), (0, 0, 0), -1)
                cv2.putText(frame, main_label_text, (25, 50), font_style, font_scale, main_label_color, font_thickness)

            out.write(frame)

        cap.release()
        out.release()
        print(f"Successfully saved video to: {save_path}")

    print("\nAll custom testing for YOLOv11 VIDEOS complete!")

# ==========================================
# PATH CONFIGURATION
# ==========================================
model_file = r"C:\Users\hatim\Desktop\FYP-File\3.Artificial Intelligence\2.Deep Learning\2.YOLOv11\weights\best.pt"
input_dir = r"C:\Users\hatim\Desktop\FYP-File\2.Camera\2.videos\Real Videos\Standard Environment"
output_dir = r"C:\Users\hatim\Desktop\FYP-File\0.best-result\4.result_YOLOv11\predict_videos\Standard Environment"

if __name__ == "__main__":
    test_yolov11_video_custom(model_file, input_dir, output_dir)