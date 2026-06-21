import pathlib
p = pathlib.Path('D:/CyberPet/Detect/tests/test_hailo_pipeline.py')
content = p.read_text(encoding='utf-8')

old = '''    def test_letterbox_bgr_to_rgb(self):
        \"\"\"BGR input to RGB output at channel dimension.\"\"\"
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[0, 0, :] = [255, 0, 0]
        tensor = self.detector._preprocess(frame)
        h, w = frame.shape[:2]
        scale = min(640 / w, 640 / h)
        new_h, new_w = int(h * scale), int(w * scale)
        dh, dw = 640 - new_h, 640 - new_w
        top, left = dh // 2, dw // 2
        self.assertEqual(tensor[top, left, 0], 0)
        self.assertEqual(tensor[top, left, 2], 255)'''

new = '''    def test_letterbox_bgr_to_rgb(self):
        \"\"\"Letterbox preserves pixel values (camera already outputs RGB).\"\"\"
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[0, 0, :] = [255, 0, 0]
        tensor = self.detector._preprocess(frame)
        h, w = frame.shape[:2]
        scale = min(640 / w, 640 / h)
        new_h, new_w = int(h * scale), int(w * scale)
        dh, dw = 640 - new_h, 640 - new_w
        top, left = dh // 2, dw // 2
        self.assertEqual(int(tensor[top, left, 0]), 255)
        self.assertEqual(int(tensor[top, left, 2]), 0)'''

content = content.replace(old, new)
p.write_text(content, encoding='utf-8')
print('Fixed')
