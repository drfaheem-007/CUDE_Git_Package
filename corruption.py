import random
import cv2
import numpy as np
from PIL import Image, ImageDraw


def add_hair_mask(image: Image.Image, hairs: int = 8) -> Image.Image:
    img = image.copy().convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for _ in range(hairs):
        x1, y1 = random.randint(0, w), random.randint(0, h)
        x2, y2 = random.randint(0, w), random.randint(0, h)
        draw.line((x1, y1, x2, y2), fill=(20, 20, 20), width=random.randint(1, 3))
    return img


def add_measurement_scale(image: Image.Image) -> Image.Image:
    img = image.copy().convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    y = random.randint(int(0.75 * h), int(0.9 * h))
    draw.line((int(0.1 * w), y, int(0.9 * w), y), fill=(245, 245, 245), width=4)
    for x in range(int(0.1 * w), int(0.9 * w), max(8, w // 20)):
        draw.line((x, y - 8, x, y + 8), fill=(245, 245, 245), width=2)
    return img


def add_light_reflection(image: Image.Image) -> Image.Image:
    arr = np.asarray(image.convert("RGB")).copy()
    h, w = arr.shape[:2]
    overlay = np.zeros_like(arr, dtype=np.float32)
    center = (random.randint(w // 4, 3 * w // 4), random.randint(h // 4, 3 * h // 4))
    cv2.circle(overlay, center, random.randint(w // 12, w // 6), (255, 255, 255), -1)
    overlay = cv2.GaussianBlur(overlay, (0, 0), sigmaX=w / 20)
    out = np.clip(arr.astype(np.float32) * 0.85 + overlay * 0.25, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def corrupt_image(image: Image.Image, corruption_type: str) -> Image.Image:
    if corruption_type == "hair_masks":
        return add_hair_mask(image)
    if corruption_type == "measurement_scales":
        return add_measurement_scale(image)
    if corruption_type == "light_reflections":
        return add_light_reflection(image)
    raise ValueError(f"Unknown corruption_type={corruption_type}")
