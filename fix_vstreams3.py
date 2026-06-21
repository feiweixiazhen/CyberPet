import pathlib

p = pathlib.Path('D:/CyberPet/Detect/RaspberryPi/vision/detector.py')
content = p.read_text(encoding='utf-8')

old = '''    def _run_inference(self, input_tensor):
        if self._network_group is None:
            raise RuntimeError(\"Detector not opened\")

        from hailo_platform import InputVStreams, OutputVStreams

        # Activate if not already
        self._ensure_activated()

        try:
            # Create input vstreams and write
            input_data = np.ascontiguousarray(input_tensor).tobytes()
            ivs = InputVStreams(self._network_group, [self._input_info])
            written = False
            for vs in ivs:
                vs.write(input_data)
                written = True
            if not written:
                raise RuntimeError(\"Could not write to input vstream\")

            # Read output
            ovs = OutputVStreams(self._network_group, [self._output_info])
            result_bytes = ovs.read(self._output_info.name)

            # Parse raw bytes as float32 flat buffer
            result = np.frombuffer(result_bytes, dtype=np.float32)
            return result

        except Exception as e:
            raise
        finally:
            # Deactivate after each frame (fresh activation each time)
            self._deactivate()'''

new = '''    def _write_input_vstream(self, network_group, input_info, data_bytes):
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

content = content.replace(old, new)
p.write_text(content, encoding='utf-8')
print('Fixed with 4 fallback approaches')
