import pathlib

p = pathlib.Path('D:/CyberPet/Detect/RaspberryPi/vision/detector.py')
content = p.read_text(encoding='utf-8')

old = '''    def _write_input_vstream(self, network_group, input_info, data_bytes):
        \"\"\"Try multiple approaches to write data to input vstream.\"\"\"
        from hailo_platform import InputVStreams

        # Approach 1: InputVStreams iteration
        try:
            ivs = InputVStreams(network_group, [input_info])
            for vs in ivs:
                vs.write(data_bytes)
                return
        except Exception:
            pass

        # Approach 2: private _vstreams attribute
        try:
            ivs = InputVStreams(network_group, [input_info])
            if hasattr(ivs, '_vstreams') and ivs._vstreams:
                ivs._vstreams[0].write(data_bytes)
                return
        except Exception:
            pass

        # Approach 3: direct C++ extension
        try:
            from hailo_platform.pyhailort import InputVStream
            vs = InputVStream(network_group, input_info)
            vs.write(data_bytes)
            return
        except Exception:
            pass

        # Approach 4: _pyhailort C++ extension
        try:
            from hailo_platform import _pyhailort
            vs = _pyhailort.InputVStream(network_group._network_group, input_info)
            vs.write(data_bytes)
            return
        except Exception:
            pass

        raise RuntimeError(\"All input vstream write methods failed\")

    def _run_inference(self, input_tensor):
        if self._network_group is None:
            raise RuntimeError(\"Detector not opened\")

        from hailo_platform import OutputVStreams, InputVStreams

        self._ensure_activated()

        try:
            input_data = np.ascontiguousarray(input_tensor).tobytes()
            self._write_input_vstream(self._network_group, self._input_info, input_data)

            # Read output
            ovs = OutputVStreams(self._network_group, [self._output_info])
            result_bytes = ovs.read(self._output_info.name)

            result = np.frombuffer(result_bytes, dtype=np.float32)
            return result

        except Exception as e:
            raise
        finally:
            self._deactivate()'''

new = '''    def _run_inference(self, input_tensor):
        if self._network_group is None:
            raise RuntimeError(\"Detector not opened\")

        from hailo_platform import InputVStreams, OutputVStreams

        self._ensure_activated()

        try:
            input_data = np.ascontiguousarray(input_tensor).tobytes()

            # Get input vstream via .get() and write
            ivs = InputVStreams(self._network_group, [self._input_info])
            vs_list = ivs.get()
            if not vs_list:
                raise RuntimeError(\"No input vstreams returned\")
            vs_list[0].write(input_data)

            # Read output via .get() and read
            ovs = OutputVStreams(self._network_group, [self._output_info])
            os_list = ovs.get()
            if not os_list:
                raise RuntimeError(\"No output vstreams returned\")
            result_bytes = os_list[0].read()

            result = np.frombuffer(result_bytes, dtype=np.float32)
            return result

        except Exception as e:
            raise'''

# Also fix _deactivate -> just remove it since ConfiguredNetwork has no deactivate
old2 = '''    def close(self):
        try:
            self._deactivate()
        except Exception:
            pass
        if self._vdevice is not None:'''

new2 = '''    def close(self):
        if self._vdevice is not None:'''

content = content.replace(old, new)
content = content.replace(old2, new2)

# Remove _deactivate method
old3 = '''    def _deactivate(self):
        if self._activated and self._network_group is not None:
            try:
                self._network_group.deactivate()
            except Exception:
                pass
            self._activated = False

    def detect'''

new3 = '''    def detect'''

content = content.replace(old3, new3)

p.write_text(content, encoding='utf-8')
print('Fixed with .get() API')
