#!/usr/bin/env python3
import sys
import subprocess
import cv2
import numpy as np

def main():
    print("[Viewer] Connecting to Gazebo /camera stream via gz topic echo...")
    proc = subprocess.Popen(
        ["gz", "topic", "-e", "-t", "/camera"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True
    )

    width = 640
    height = 480
    expected_bytes = width * height * 3

    print("[Viewer] Window opened. Press 'q' or ESC in the window to close.")
    cv2.namedWindow("PX4 x500 Forward Camera (Harmonic)", cv2.WINDOW_AUTOSIZE)

    while True:
        line = proc.stdout.readline()
        if not line:
            break
        if line.startswith("width:"):
            width = int(line.split(":")[1].strip())
        elif line.startswith("height:"):
            height = int(line.split(":")[1].strip())
            expected_bytes = width * height * 3
        elif line.startswith('data: "'):
            # Read image raw content escaping octal
            raw_str = line[7:-2] # strip data: " and "\n
            raw_bytes = raw_str.encode('latin1').decode('unicode-escape').encode('latin1')
            if len(raw_bytes) >= expected_bytes:
                img = np.frombuffer(raw_bytes[:expected_bytes], dtype=np.uint8).reshape((height, width, 3))
                # Gazebo publishes RGB, OpenCV displays BGR
                img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                cv2.imshow("PX4 x500 Forward Camera (Harmonic)", img_bgr)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break

    proc.terminate()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
