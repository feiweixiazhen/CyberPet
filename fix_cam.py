import re
path = "D:/CyberPet/Detect/RaspberryPi/vision/camera.py"
with open(path, encoding="utf-8") as f:
    src = f.read()

# Remove ALL cv2.cvtColor lines
src = re.sub(r"\s*image = cv2\.cvtColor.*\n", "\n", src)

# Remove any stray import cv2 in read()
src = src.replace("import cv2\n        ok, image = self._capture.read()", "        ok, image = self._capture.read()")

# Add cv2 import and BGR->RGB only for OpenCVCamera.read()
# Find the section after OpenCVCamera.read's capture
marker1 = "ok, image = self._capture.read()"
marker2 = "if not ok or image is None:"
# Add import before the first marker
idx = src.find(marker1)
if idx >= 0:
    insert = "        import cv2\n"
    src = src[:idx] + insert + src[idx:]
    print("Added cv2 import to OpenCV read")

# Add conversion after the height/width line in OpenCV section
marker3 = "return Frame(image=image, width=width, height=height)"
# Find the FIRST occurrence (OpenCVCamera)
idx = src.find(marker3)
if idx >= 0:
    insert = "        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)\n"
    src = src[:idx] + insert + src[idx:]
    print("Added BGR->RGB for OpenCV camera")

with open(path, "w", encoding="utf-8") as f:
    f.write(src)
print("Done")
