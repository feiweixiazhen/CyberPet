content = open('D:/CyberPet/Detect/RaspberryPi/vision/detector.py', encoding='utf-8').read()

old = '''        cmd = [
            self.config.rpicam_bin,
            "--nopreview",
            "-t", "0",
            "--post-process-file", str(json_path.resolve()),
            "--lores-width", str(self.config.input_width),
            "--lores-height", str(self.config.input_height),
        ]'''

new = '''        show_preview = getattr(self.config, 'show_preview', True)
        cmd = [self.config.rpicam_bin]
        if show_preview:
            cmd.append("--qt-preview")
        else:
            cmd.append("--nopreview")
        cmd += ["-t", "0",
                "--post-process-file", str(json_path.resolve()),
                "--lores-width", str(self.config.input_width),
                "--lores-height", str(self.config.input_height)]'''

if old in content:
    content = content.replace(old, new)
    open('D:/CyberPet/Detect/RaspberryPi/vision/detector.py', 'w', encoding='utf-8').write(content)
    print('detector.py updated')
else:
    print('Pattern not found')
    # Find cmd block
    idx = content.find('cmd = [')
    if idx >= 0:
        print(content[idx:idx+400])
