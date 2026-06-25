# Real-Time Robotic Visual Inspection System for Pipe Defect Detection Using YOLOv11

This repository contains the official source code, deep learning model configurations, and deployment scripts for a **Real-Time Robotic Visual Inspection System** designed to detect internal pipeline defects. The system is fully deployed on a **Raspberry Pi 4B** architecture utilizing an optimized **YOLOv11** object detection model.

---

## 🚀 Key Features
* **Multi-Threaded Architecture:** Isolates pipeline processes into 3 core concurrent hardware threads (Camera Capture, AI Inference Engine, and Flask Web Server) to eliminate execution bottlenecks.
* **Real-Time Edge AI Inference:** Embedded deployment of a customized YOLOv11 framework capable of classifying defects (e.g., ruptures, obstacles, misalignments, deformations) dynamically.
* **Live HUD Streaming via VLC/Web:** Integrated Flask framework providing low-latency multipart JPEG streaming overlaid with precision bounding boxes and class-specific color codes.
* **Interactive Curses Locomotion Override:** Integrated terminal-based keyboard control system using the Python `curses` core module with active PWM safety auto-braking (0.2s timeout).

---

## 🛠️ Hardware Requirements
* **Microcontroller/SBC:** Raspberry Pi 4B (4GB/8GB RAM recommended)
* **Imaging Module:** Raspberry Pi Camera Module 2 (PiCamera2 API)
* **Motor Driver & Actuators:** L298N H-Bridge Motor Driver + 4x DC Motors
* **Power Supply:** Independent power isolation for logic cores and motor chassis

---

## 📂 Project Directory Structure
```text
.
├── models/
│   └── best_yolov11.pt                  # Cloud-optimized YOLOv11 weights from Google Colab
├── Train & Test/                        # Automated local directory for tarinning and testing defect logs & recordings
├── Real-time Robot Inspection.py        # Core orchestration program (Hardware Control, AI, & Flask Server)
├── data.yaml                            # System dependency manifest
└── README.md                            # System documentation
