"""为 corridor.world 生成对应的静态占据栅格；仅用于仿真基线。"""
from pathlib import Path

root = Path(__file__).resolve().parent
width, height, resolution = 160, 80, 0.05
origin_x, origin_y = -2.0, -2.0
pixels = bytearray()
for row in range(height):
    y = origin_y + (height - 1 - row + 0.5) * resolution
    for col in range(width):
        x = origin_x + (col + 0.5) * resolution
        outside = x <= -1.0 or x >= 5.0 or abs(y) >= 1.2
        obstacle = abs(x - 2.0) <= 0.225 and abs(y - 0.25) <= 0.225
        pixels.append(0 if outside or obstacle else 254)
(root / "corridor.pgm").write_bytes(f"P5\n{width} {height}\n255\n".encode("ascii") + pixels)
