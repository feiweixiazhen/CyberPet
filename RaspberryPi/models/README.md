# Model files

Put trained or exported YOLO models here.

Recommended Raspberry Pi 5 layout:

```text
RaspberryPi/models/cyber_pet_ncnn_model/
```

Then set:

```json
{
  "detector": "yolo",
  "yolo": {
    "model_path": "RaspberryPi/models/yolov8n.hef"
  }
}
```
