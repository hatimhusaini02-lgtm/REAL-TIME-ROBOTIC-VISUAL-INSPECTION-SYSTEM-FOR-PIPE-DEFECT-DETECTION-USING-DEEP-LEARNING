import sys
from types import ModuleType

# =========================================================================
# VIRTUAL ENVIRONMENT BYPASS FOR PYKMS / KMS MODULES
# This must remain at the absolute top to prevent both picamera2 & torch crashes
# =========================================================================
class MockModule(ModuleType):
    def __init__(self, name):
        super().__init__(name)
        self.__file__ = f"{name}.py"
        self.__path__ = []
        self.__spec__ = None

    def __getattr__(self, name):
        if name.startswith('__') and name.endswith('__'):
            return ""
        return MockModule(name)

    def __call__(self, *args, **kwargs):
        return MockModule('mock')

sys.modules['kms'] = MockModule('kms')
sys.modules['pykms'] = MockModule('pykms')

# Standard & Third-Party Library Imports
import cv2
import time
import os
import threading
import RPi.GPIO as GPIO
import curses
from flask import Flask, Response
from picamera2 import Picamera2
from ultralytics import YOLO

# =====================================================================
# CONFIGURATION: SETUP HARDWARE PINS & SPEED
# =====================================================================
IN1, IN2, IN3, IN4 = 17, 27, 22, 23

# !!! SPEED CONFIGURATION !!!
# Change this value (0 to 100) to adjust how fast your robot moves.
MOTOR_SPEED = 50 

# Setup GPIO
GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)
for pin in [IN1, IN2, IN3, IN4]:
    GPIO.setup(pin, GPIO.OUT)

# Setup PWM at 100Hz frequency
pwm_in1 = GPIO.PWM(IN1, 100)
pwm_in2 = GPIO.PWM(IN2, 100)
pwm_in3 = GPIO.PWM(IN3, 100)
pwm_in4 = GPIO.PWM(IN4, 100)

# Initialize PWM with 0 (Motors stopped initially)
pwm_in1.start(0)
pwm_in2.start(0)
pwm_in3.start(0)
pwm_in4.start(0)

# Flask Server Setup
app = Flask(__name__)

print("Loading AI model, please wait...")
model = YOLO("best_yolov11.pt")

print("Setting up Camera...")
picam2 = Picamera2()
picam2.configure(picam2.create_video_configuration(main={"size": (640, 480)}))
picam2.start()
print("Camera is ready!")

results_folder = "fyp_result"
os.makedirs(results_folder, exist_ok=True)

# Global Shared Memory Variables for Thread Isolation
shared_raw_frame = None  
shared_boxes = []        
vlc_connected = False
start_time = 0
running = True

# Helper function for PWM motor driving
def drive(speed_in1, speed_in2, speed_in3, speed_in4):
    pwm_in1.ChangeDutyCycle(speed_in1)
    pwm_in2.ChangeDutyCycle(speed_in2)
    pwm_in3.ChangeDutyCycle(speed_in3)
    pwm_in4.ChangeDutyCycle(speed_in4)

# Cleanup function for safe hardware shutdown
def safely_shutdown_hardware():
    global running
    running = False
    drive(0, 0, 0, 0)
    pwm_in1.stop()
    pwm_in2.stop()
    pwm_in3.stop()
    pwm_in4.stop()
    GPIO.cleanup()
    try:
        picam2.stop()
    except:
        pass

# =====================================================================
# THREAD 1: DEDICATED HARDWARE CAPTURE
# =====================================================================
def camera_capture_task():
    global shared_raw_frame, running
    print("?? Camera Capture Thread Started...")
    while running:
        try:
            frame = picam2.capture_array()
            if frame is not None:
                shared_raw_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        except Exception as e:
            print(f"Camera hardware read error: {e}")
        time.sleep(0.01)

# =====================================================================
# THREAD 2: AI ENGINE (Object Detection & Recording)
# =====================================================================
def background_ai_task():
    global shared_raw_frame, shared_boxes, vlc_connected, start_time, running
    
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    video_path = os.path.join(results_folder, 'AI_record_1min.avi')
    out = cv2.VideoWriter(video_path, fourcc, 5.0, (640, 480))
    
    print("?? AI Processing Thread Started...")
    image_count = 1
    
    while running:
        if vlc_connected and shared_raw_frame is not None:
            # Handle automatic 1-minute shutdown
            if time.time() - start_time > 60:
                print("\n=======================================")
                print("?? 1 MINUTE COMPLETED! AUTO-STOPPING...")
                print(f"Results saved in directory: {results_folder}")
                print("=======================================")
                out.release()
                safely_shutdown_hardware()
                os._exit(0)
            
            frame_to_process = shared_raw_frame.copy()
            results = model.predict(source=frame_to_process, conf=0.40, imgsz=320, verbose=False)
            
            boxes_data = []
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                boxes_data.append((x1, y1, x2, y2, cls_id, conf))
            
            shared_boxes = boxes_data
            
            # Draw custom colors on the recording stream as well
            annotated_frame = frame_to_process.copy()
            for (x1, y1, x2, y2, cls_id, conf) in boxes_data:
                class_name = model.names[cls_id].lower()
                
                # Default color is White (BGR)
                box_color = (255, 255, 255)
                if "rupture" in class_name: box_color = (0, 0, 255)       # Red
                elif "obstacle" in class_name: box_color = (0, 255, 0)     # Green
                elif "misalignment" in class_name: box_color = (255, 0, 0) # Blue
                elif "deformation" in class_name: box_color = (0, 255, 255) # Yellow
                
                label = f"{model.names[cls_id]} {int(conf*100)}%"
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, 2)
                label_y = max(20, y1)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(annotated_frame, (x1, label_y - 20), (x1 + tw, label_y), box_color, -1)
                cv2.putText(annotated_frame, label, (x1, label_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

            out.write(annotated_frame)
            
            if len(boxes_data) > 0:
                img_name = f"{results_folder}/defect_{image_count}_{int(time.time())}.jpg"
                cv2.imwrite(img_name, annotated_frame)
                print(f"?? Anomaly Detected! Snapshot saved: {img_name}")
                image_count += 1
                
        time.sleep(0.05)

# =====================================================================
# THREAD 3 ROUTE: LIVE WEB & VLC STREAM ENGINE (WITH CUSTOM COLORS)
# =====================================================================
def fast_vlc_stream():
    global shared_raw_frame, shared_boxes, start_time, vlc_connected
    
    if not vlc_connected:
        print("VLC Connected! 60-second execution timer initialized...")
        start_time = time.time()
        vlc_connected = True
    
    while True:
        if shared_raw_frame is not None:
            try:
                display_frame = shared_raw_frame.copy()
                current_boxes = shared_boxes
                
                for (x1, y1, x2, y2, cls_id, conf) in current_boxes:
                    class_name = model.names[cls_id].lower()
                    
                    # Custom Class Bounding Box Color Mapping (BGR format)
                    box_color = (255, 255, 255) # Default white
                    if "rupture" in class_name:
                        box_color = (0, 0, 255)       # Red
                    elif "obstacle" in class_name:
                        box_color = (0, 255, 0)       # Green
                    elif "misalignment" in class_name:
                        box_color = (255, 0, 0)       # Blue
                    elif "deformation" in class_name:
                        box_color = (0, 255, 255)     # Yellow
                    
                    label = f"{model.names[cls_id]} {int(conf*100)}%"
                    
                    # Draw Bounding Box & Label Ribbon
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), box_color, 2)
                    label_y = max(20, y1)
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(display_frame, (x1, label_y - 20), (x1 + tw, label_y), box_color, -1)
                    cv2.putText(display_frame, label, (x1, label_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
                
                ret, buffer = cv2.imencode('.jpg', display_frame)
                frame_bytes = buffer.tobytes()

                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                       
            except Exception:
                break
        time.sleep(0.03)

@app.route('/video_feed')
def video_feed():
    return Response(fast_vlc_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

def run_flask_server():
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)

# =====================================================================
# MAIN THREAD INTERFACE: ROBOT MOTOR KEYBOARD CONTROL (CURSES)
# =====================================================================
def robot_control(stdscr):
    stdscr.nodelay(True)
    stdscr.clear()
    
    stdscr.addstr("====================================================\n")
    stdscr.addstr("    ROBOT CONTROL PANEL & AI HUD STREAM (FYP)      \n")
    stdscr.addstr("====================================================\n")
    stdscr.addstr(f"  Current PWM Speed Duty Cycle : {MOTOR_SPEED}%\n")
    stdscr.addstr("  Flask Live Server Target URL : http://<IP_RASPBERRY_PI>:5000/video_feed\n")
    stdscr.addstr("====================================================\n")
    stdscr.addstr("  ??  ARROW KEY UP       : DRIVE FORWARD (SLOW)\n")
    stdscr.addstr("  ??  ARROW KEY DOWN     : REVERSE BACKWARD (SLOW)\n")
    stdscr.addstr("====================================================\n")
    stdscr.addstr("\n[Info: 60s countdown begins immediately upon VLC/Web client connection]\n")
    stdscr.addstr("[Action: Close this terminal instance to safely terminate systems]")
    
    last_time = time.time()
    global running
    
    while running:
        key = stdscr.getch()
        
        if key != -1:
            last_time = time.time()
            
            # ?? KEY UP: Drive Forward
            if key == curses.KEY_UP:
                drive(MOTOR_SPEED, 0, MOTOR_SPEED, 0)
                
            # ?? KEY DOWN: Reverse Backward
            elif key == curses.KEY_DOWN:
                drive(0, MOTOR_SPEED, 0, MOTOR_SPEED)
                
        # Auto-Brake Mechanism: If no keys are registered for 0.2s, clear outputs
        if time.time() - last_time > 0.2:
            drive(0, 0, 0, 0)
            
        time.sleep(0.05)

# =====================================================================
# EXECUTION CORE
# =====================================================================
if __name__ == '__main__':
    # 1. Start Camera Hardware Thread
    cam_thread = threading.Thread(target=camera_capture_task)
    cam_thread.daemon = True
    cam_thread.start()

    # 2. Start Background AI Thread
    ai_thread = threading.Thread(target=background_ai_task)
    ai_thread.daemon = True
    ai_thread.start()

    # 3. Start Flask Web Server Thread
    flask_thread = threading.Thread(target=run_flask_server)
    flask_thread.daemon = True
    flask_thread.start()

    print("\n==================================================")
    print("?? ALL SYSTEMS ONLINE! OPENING INTERFACE...")
    print("==================================================")
    time.sleep(1)

    try:
        # 4. Initiate Keyboard Handling Core
        curses.wrapper(robot_control)
    finally:
        safely_shutdown_hardware()