import pathlib, json

p = pathlib.Path("D:/CyberPet/Detect/RaspberryPi/vision_config.example.json")
cfg = json.loads(p.read_text(encoding="utf-8"))
if "hailo" in cfg:
    cfg["hailo"]["hef_path"] = "/usr/share/hailo-models/yolov8s_h8l.hef"
    cfg["hailo"]["labels_path"] = "RaspberryPi/models/coco_classes.json"
p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("Config updated:", json.dumps(cfg["hailo"]))
