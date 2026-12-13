#!/usr/bin/env python3
"""Create a deterministic, synthetic reference without using personal inputs."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
args = parser.parse_args()
args.output.parent.mkdir(parents=True, exist_ok=True)
image = Image.new("RGB", (320, 192), "#95b6c9")
draw = ImageDraw.Draw(image)
draw.rectangle((0, 133, 320, 192), fill="#d8c3a2")
draw.ellipse((93, 139, 234, 164), fill="#a5937b")
draw.ellipse((191, 74, 243, 126), outline="#b8312d", width=12)
draw.rounded_rectangle((108, 68, 208, 151), radius=16, fill="#cb4238")
draw.ellipse((108, 59, 208, 82), fill="#ea7760")
draw.ellipse((117, 64, 199, 77), fill="#493026")
for x in (133, 158, 183):
    draw.line([(x, 51), (x - 4, 41), (x + 3, 30), (x, 19)], fill="#e4edf0", width=3)
image.save(args.output)
print(args.output)
