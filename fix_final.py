import pathlib
p = pathlib.Path('D:/CyberPet/Detect/RaspberryPi/vision/detector.py')
c = p.read_text(encoding='utf-8')

old_block = '''            # Get input vstream via .get() and write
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
            os_list[0].read()"""

new_block = '''            # Get fresh stream info each frame
            fresh_in = self._network_group.get_input_vstream_infos()
            ivs = InputVStreams(self._network_group, fresh_in)
            in_vs = ivs.get(fresh_in[0].name)
            in_vs.write(input_data)

            # Read output
            fresh_out = self._network_group.get_output_vstream_infos()
            ovs = OutputVStreams(self._network_group, fresh_out)
            out_vs = ovs.get(fresh_out[0].name)
            result_bytes = out_vs.read()
            result = np.frombuffer(result_bytes, dtype=np.float32)"""

c = c.replace(old_block, new_block)
p.write_text(c, encoding='utf-8')
import ast; ast.parse(c); print('OK')
