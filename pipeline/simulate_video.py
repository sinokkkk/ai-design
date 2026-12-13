"""用 TT100K 道路照片和透明标志图制作模拟行车视频，不加载识别模型。"""
import argparse
import math
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import PROJECT_ROOT, dataset_root

WIDTH, HEIGHT, FPS = 1920, 1080, 25
SECONDS = 5
FOCAL = 1120
CAMERA_HEIGHT = 2.4

# 背景编号、消失点（按 640 像素宽的取景框标定）、左右路肩距离、车速、三组标志。
# 每组按从下到上的顺序安装，正负号表示第一根杆在道路右侧或左侧。
SCENES = [
    (7077, 320, 181, 6.4, 5.8, 7.0,  1, (("p11", "pl40"), ("p5",), ("ip",))),
    (1770, 324, 193, 6.6, 5.6, 9.0, -1, (("p6",), ("pm10", "w47"), ("i4",))),
    (37959, 330, 180, 4.9, 3.3, 6.5, 1, (("pn",), ("p23",), ("pl40", "w55"))),
    (32818, 322, 181, 7.2, 7.4, 10.0, 1, (("w58",), ("p12", "p6"), ("w59",))),
    (54980, 325, 177, 4.1, 3.6, 5.0, -1, (("w30",), ("pm10", "w32"), ("w13",))),
    (58275, 319, 178, 6.7, 6.3, 7.5, 1, (("p19",), ("i13",), ("pn", "w45"))),
]


@lru_cache
def sign_texture(path):
    """裁掉透明留白，预乘透明度使缩小后的边缘不带白边。"""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    x, y, w, h = cv2.boundingRect(image[:, :, 3])
    texture = image[y:y + h, x:x + w].astype(np.float32)
    texture[:, :, 3] /= 255
    texture[:, :, :3] = (texture[:, :, :3] * 0.88 + 13) * texture[:, :, 3:]
    return texture


def draw_sign(frame, texture, x, y, size, side):
    """标志牌略朝车道倾斜，越靠近相机，左右两侧的透视差越明显。"""
    h, w = texture.shape[:2]
    half = size * 0.5
    corners = np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    dx = corners[:, 0] * half
    dy = corners[:, 1] * half * h / w
    depth = 1 + side * dx * 0.12 / FOCAL
    dst = np.column_stack(((x + dx - WIDTH / 2) / depth + WIDTH / 2,
                           (y + dy - HEIGHT / 2) / depth + HEIGHT / 2)).astype(np.float32)
    left, top, width, height = cv2.boundingRect(dst)
    right, bottom = min(WIDTH, left + width + 2), min(HEIGHT, top + height + 2)
    left, top = max(0, left - 2), max(0, top - 2)
    if left >= right or top >= bottom:
        return
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    matrix = cv2.getPerspectiveTransform(src, dst - np.float32([left, top]))
    patch = cv2.warpPerspective(texture, matrix, (right - left, bottom - top))
    patch = cv2.GaussianBlur(patch, (3, 3), 0.65)
    region = frame[top:bottom, left:right]
    region[:] = patch[:, :, :3] + region * (1 - patch[:, :, 3:])


def draw_post(frame, marks, codes, x, horizon, scale, side):
    """按相机高度和透视比例确定杆脚、杆身及各块标志的安装位置。"""
    center = round(x)
    foot = round(horizon + CAMERA_HEIGHT * scale)
    top = round(horizon - (0.85 + (len(codes) - 1) * 1.16) * scale)
    width = max(2, round(0.095 * scale))
    cv2.ellipse(frame, (center, foot), (width * 2, max(1, width // 3)), 0, 0, 360,
                (61, 62, 61), -1, cv2.LINE_AA)
    for offset, thickness, color in (
        (0, width, (82, 82, 78)),
        (-width // 8, round(width * 0.72), (167, 168, 162)),
        (-width // 4, max(1, width // 5), (215, 217, 211)),
    ):
        cv2.line(frame, (center + offset, top), (center + offset, foot), color, thickness, cv2.LINE_AA)
    for i, code in enumerate(codes):
        texture = sign_texture(marks / f"{code}.png")
        y = horizon - (0.85 + i * 1.16) * scale
        draw_sign(frame, texture, x, y, 1.08 * scale, side)


def render_scene(root, scene):
    number, vx, vy, left, right, speed, first_side, groups = scene
    photo = cv2.imread(str(root / "other" / f"{number}.jpg"))
    marks = root / "marks/pad-all"
    cx, cy = vx * 3, vy * 3
    # 用路面和两侧街景估算相对深度。近处移动快，远处的消失点保持稳定。
    gy, gx = np.mgrid[0:HEIGHT:4, 0:WIDTH:4].astype(np.float32)
    gx, gy = gx - cx, gy - cy
    road = gy / CAMERA_HEIGHT
    sides = np.maximum(-gx / left, gx / right)
    near = np.maximum(road, sides) / FOCAL
    origin = np.float32([vx, vy + 134]) * (photo.shape[1] / 640)

    for index in range(SECONDS * FPS):
        t = index / FPS
        sway = 4 * math.sin(1.5 * t) + math.sin(6 * t)
        bounce = 1.6 * math.sin(4 * t) + 0.5 * math.sin(13 * t)
        # 单张照片没有后续视野，限制背景推进幅度，避免过度拉伸。
        zoom = 1.035 + 0.047 * t + 0.88 * t * near
        coords = np.dstack((gx - sway, gy - bounce)) * (photo.shape[1] / WIDTH)
        coords = coords / zoom[:, :, None] + origin
        grid = cv2.resize(coords, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        frame = cv2.remap(photo, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # 在道路两侧交替布置标志。由远及近绘制，投影尺寸与距离成反比。
        for i in (2, 1, 0):
            side = first_side * (-1) ** i
            lateral = right if side > 0 else -left
            edge = WIDTH - cx if side > 0 else cx
            pass_time = (1.40, 3.27, 5.34)[i]
            distance = FOCAL * abs(lateral) / edge + speed * (pass_time - t)
            if distance <= 0:
                continue
            scale = FOCAL / distance
            x = cx + sway + lateral * scale
            if -scale < x < WIDTH + scale:
                draw_post(frame, marks, groups[i], x, cy + bounce, scale, side)
        yield frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path)
    root = dataset_root(parser.parse_args().dataset_root) / "tt100k/data"
    output = PROJECT_ROOT / "output/simulated_drive.mp4"
    output.parent.mkdir(exist_ok=True)
    font = ImageFont.truetype("msyh.ttc" if sys.platform == "win32" else "NotoSansCJK-Regular.ttc", 23)
    label = Image.new("RGB", (248, 44), (23, 31, 37))
    ImageDraw.Draw(label).text((14, 6), "模拟视频  /  TT100K", font=font, fill="white")
    tag = cv2.cvtColor(np.asarray(label), cv2.COLOR_RGB2BGR)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise OSError(f"无法创建视频 {output}")
    try:
        for i, scene in enumerate(SCENES, 1):
            print(f"{i}/{len(SCENES)}  {scene[0]}.jpg", flush=True)
            for frame in render_scene(root, scene):
                frame[28:72, 32:280] = tag
                writer.write(frame)
    finally:
        writer.release()
    print(output)


if __name__ == "__main__":
    main()
