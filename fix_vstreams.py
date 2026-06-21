import pathlib

p = pathlib.Path('D:/CyberPet/Detect/RaspberryPi/vision/detector.py')
content = p.read_text(encoding='utf-8')

# Replace the bad import
old_import = '''            from hailo_platform.pyhailort import InputVStream, OutputVStream
            import numpy as np'''

new_import = '''            from hailo_platform import InputVStreams, OutputVStreams

            from hailo_platform.pyhailort import InputVStream, OutputVStream
            import numpy as np'''

content = content.replace(old_import, new_import)

# Replace the input write section
old_write = '''            ivs = InputVStream(self._network_group, self._input_info)
            ivs.write(input_data)'''

new_write = '''            ivs_all = InputVStreams(self._network_group, [self._input_info])
            written = False
            for vs in ivs_all:
                vs.write(input_data)
                written = True
            if not written:
                # Fallback: try singular class
                try:
                    ivs = InputVStream(self._network_group, self._input_info)
                    ivs.write(input_data)
                except Exception:
                    pass'''

content = content.replace(old_write, new_write)

# Replace the output read section
old_read = '''            ovs = OutputVStream(self._network_group, self._output_info)
            output_bytes = ovs.read()'''

new_read = '''            ovs_all = OutputVStreams(self._network_group, [self._output_info])
            output_bytes = ovs_all.read(self._output_info.name)'''

content = content.replace(old_read, new_read)

p.write_text(content, encoding='utf-8')
print('Fixed VStream import and I/O')
