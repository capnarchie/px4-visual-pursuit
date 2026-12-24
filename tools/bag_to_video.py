#!/usr/bin/env python3
"""
Convert rosbag2 image topic (/camera/image_raw) to an MP4 video file.
Usage:
    python3 tools/bag_to_video.py bags/bag_circle [output.mp4] [--fps 30]
"""

import sys
import os
import argparse
import cv2
import cv_bridge
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image

def convert_bag_to_video(bag_path, output_path=None, topic_name="/camera/image_raw", fps=30.0):
    if not os.path.isdir(bag_path):
        print(f"Error: Bag directory not found: {bag_path}")
        sys.exit(1)

    if output_path is None:
        bag_name = os.path.basename(os.path.normpath(bag_path))
        output_path = os.path.join(os.path.dirname(os.path.normpath(bag_path)), f"{bag_name}.mp4")

    print(f"Reading bag: {bag_path}")
    print(f"Extracting topic: {topic_name}")
    print(f"Output video: {output_path}")

    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=bag_path, storage_id="mcap")
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr", output_serialization_format="cdr"
    )
    reader.open(storage_options, converter_options)

    bridge = cv_bridge.CvBridge()
    writer = None
    count = 0

    is_gif = output_path.endswith('.gif')
    temp_mp4 = output_path.replace('.gif', '_temp.mp4') if is_gif else None
    actual_video_path = temp_mp4 if is_gif else output_path

    while reader.has_next():
        topic, data, stamp = reader.read_next()
        if topic == topic_name:
            msg = deserialize_message(data, Image)
            img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            if writer is None:
                h, w = img.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(actual_video_path, fourcc, float(fps), (w, h))
            writer.write(img)
            count += 1
            if count % 150 == 0:
                print(f"  Processed {count} frames...")

    if writer is not None:
        writer.release()
        if is_gif:
            print(f"Converting MP4 to optimized GIF: {output_path}...")
            cmd = f'ffmpeg -y -i "{temp_mp4}" -vf "fps=15,scale=480:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer" "{output_path}" -loglevel error'
            ret = os.system(cmd)
            if os.path.exists(temp_mp4):
                os.remove(temp_mp4)
            if ret == 0:
                print(f"Done! Successfully wrote {count} frames to GIF: {output_path}")
            else:
                print(f"Error during GIF conversion (exit code {ret})")
        else:
            print(f"Done! Successfully wrote {count} frames to {output_path}")
    else:
        print(f"Error: No images found on topic '{topic_name}' in {bag_path}")

def main():
    parser = argparse.ArgumentParser(description="Export rosbag image topic to MP4 video")
    parser.add_argument("bag", help="Path to bag folder")
    parser.add_argument("output", nargs="?", default=None, help="Output MP4 path (optional)")
    parser.add_argument("--topic", default="/camera/image_raw", help="Image topic name")
    parser.add_argument("--fps", type=float, default=30.0, help="Output video FPS")
    args = parser.parse_args()

    convert_bag_to_video(args.bag, args.output, args.topic, args.fps)

if __name__ == "__main__":
    main()
