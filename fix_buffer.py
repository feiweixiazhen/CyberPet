import pathlib

p = pathlib.Path('D:/CyberPet/Detect/RaspberryPi/vision/detector.py')
content = p.read_text(encoding='utf-8')

# Fix the open() method to properly calculate flat buffer size
old_open = '''    def open(self):
        try:
            from hailo_platform import VDevice
        except ImportError as exc:
            raise RuntimeError(\"hailo_platform package required for Hailo detector\") from exc

        hef_path = str(self.config.hef_path)
        if not Path(hef_path).exists():
            raise FileNotFoundError(f\"HEF model not found: {hef_path}\")

        self._vdevice = VDevice()
        self._infer_model = self._vdevice.create_infer_model(hef_path)

        self._input_name = self._infer_model.input_names[0]
        self._output_name = self._infer_model.output_names[0]

        # CRITICAL: Set NMS thresholds BEFORE configure() so they propagate
        out = self._infer_model.output(self._output_name)
        out.set_nms_score_threshold(self.config.confidence_threshold)
        out.set_nms_iou_threshold(self.config.nms_iou_threshold)
        # Use compiled max_bboxes_per_class (must match HEF)
        out.set_nms_max_proposals_per_class(self.config.max_boxes)

        # Configure the model (thresholds from above propagate here)
        self._configured_model = self._infer_model.configure()

        # Create bindings ONCE, reuse each frame
        self._bindings = self._configured_model.create_bindings()

        # Query flat output NMS buffer layout
        flat_size = self._infer_model.output(self._output_name).shape[0]
        self._flat_output_size = flat_size
        self._stride = flat_size // self._num_classes
        self._max_per_class = (self._stride - 1) // 5

        # Pre-allocate output buffer
        self._output_buf = np.zeros(self._flat_output_size, dtype=np.float32)'''

new_open = '''    def open(self):
        try:
            from hailo_platform import VDevice
        except ImportError as exc:
            raise RuntimeError(\"hailo_platform package required for Hailo detector\") from exc

        hef_path = str(self.config.hef_path)
        if not Path(hef_path).exists():
            raise FileNotFoundError(f\"HEF model not found: {hef_path}\")

        self._vdevice = VDevice()
        self._infer_model = self._vdevice.create_infer_model(hef_path)

        self._input_name = self._infer_model.input_names[0]
        self._output_name = self._infer_model.output_names[0]

        # CRITICAL: Set NMS thresholds BEFORE configure() so they propagate
        out = self._infer_model.output(self._output_name)
        out.set_nms_score_threshold(self.config.confidence_threshold)
        out.set_nms_iou_threshold(self.config.nms_iou_threshold)
        out.set_nms_max_proposals_per_class(self.config.max_boxes)

        # Configure the model (thresholds from above propagate here)
        self._configured_model = self._infer_model.configure()

        # Create bindings ONCE, reuse each frame
        self._bindings = self._configured_model.create_bindings()

        # Query flat output NMS buffer layout
        # out.shape can be:
        #   [N]         -> flat buffer size (e.g. [5010])
        #   (C, 5, M)   -> NMS shape (classes, vals, max_per_class)
        s = out.shape
        if hasattr(s, '__len__') and len(s) == 1:
            # Flat buffer size directly
            flat_size = int(s[0])
        elif hasattr(s, '__len__') and len(s) == 3:
            # NMS shape (C, 5, M) -> calculate flat: C * (1 + 5*M)
            flat_size = int(s[0] * (1 + s[1] * s[2]))
        else:
            flat_size = int(s[0])  # fallback

        self._flat_output_size = flat_size
        self._stride = flat_size // self._num_classes
        self._max_per_class = (self._stride - 1) // 5

        # Pre-allocate output buffer
        self._output_buf = np.zeros(self._flat_output_size, dtype=np.float32)'''

content = content.replace(old_open, new_open)

p.write_text(content, encoding='utf-8')
print('Fixed buffer size calculation')
