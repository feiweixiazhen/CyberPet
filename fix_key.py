import pathlib

p = pathlib.Path('D:/CyberPet/Detect/RaspberryPi/vision/detector.py')
content = p.read_text(encoding='utf-8')

old = '''            input_data = np.ascontiguousarray(input_tensor).tobytes()

            # Get input vstream via .get() and write
            ivs = InputVStreams(self._network_group, [self._input_info])
            vs_list = ivs.get(self._input_info.name)
            if not vs_list:
                raise RuntimeError(\"No input vstreams returned\")
            vs_list[0].write(input_data)

            # Read output via .get() and read
            ovs = OutputVStreams(self._network_group, [self._output_info])
            os_list = ovs.get(self._output_info.name)
            if not os_list:
                raise RuntimeError(\"No output vstreams returned\")
            os_list[0].read()'''

new = '''            input_data = np.ascontiguousarray(input_tensor).tobytes()

            # Get fresh stream info + create vstream via .get()
            fresh_in_infos = self._network_group.get_input_vstream_infos()
            ivs = InputVStreams(self._network_group, fresh_in_infos)
            in_name = fresh_in_infos[0].name
            in_vs = ivs.get(in_name)
            in_vs.write(input_data)

            # Read output
            fresh_out_infos = self._network_group.get_output_vstream_infos()
            ovs = OutputVStreams(self._network_group, fresh_out_infos)
            out_name = fresh_out_infos[0].name
            out_vs = ovs.get(out_name)
            result_bytes = out_vs.read()
            result = np.frombuffer(result_bytes, dtype=np.float32)'''

content = content.replace(old, new)
p.write_text(content, encoding='utf-8')
import ast; ast.parse(p.read_text(encoding='utf-8')); print('OK')
