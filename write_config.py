import pathlib
content = pathlib.Path('D:/CyberPet/Detect/RaspberryPi/vision/config.py').read_text(encoding='utf-8')
content = content.replace(
    'hef_path: str = "RaspberryPi/models/yolov8n.hef"',
    'hef_path: str = "/usr/share/hailo-models/yolov8s_h8l.hef"'
).replace(
    'labels_path: str = "RaspberryPi/models/class.json"',
    'labels_path: str = "RaspberryPi/models/coco_classes.json"'
)
pathlib.Path('D:/CyberPet/Detect/RaspberryPi/vision/config.py').write_text(content, encoding='utf-8')
print('Config updated')
