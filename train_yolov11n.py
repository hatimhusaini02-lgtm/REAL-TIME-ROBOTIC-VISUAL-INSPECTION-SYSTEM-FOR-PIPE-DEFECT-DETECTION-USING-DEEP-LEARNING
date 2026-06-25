from ultralytics import YOLO


model_yolo = YOLO('yolo11n.pt')

results_yolo = model_yolo.train(
    data=f"{dataset.location}/data.yaml",
    epochs=100,
    imgsz=640,
    batch=32,
    project='/content/drive/MyDrive/FYP_Pipe_Project',
    name='YOLOv11_Result'
)