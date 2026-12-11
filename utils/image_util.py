import time
import cv2
import numpy as np
import logging
from typing import Dict, Optional


# --------------------- 工具函数 ---------------------
def resize_pad_square(img, size=256, pad_color=(0, 0, 0)):
    """
    将图像填充为正方形后 resize
    """
    if img is None:
        return None
    h, w = img.shape[:2]
    max_side = max(h, w)
    pad_top = (max_side - h) // 2
    pad_bottom = max_side - h - pad_top
    pad_left = (max_side - w) // 2
    pad_right = max_side - w - pad_left
    padded = cv2.copyMakeBorder(img, pad_top, pad_bottom, pad_left, pad_right,
                                cv2.BORDER_CONSTANT, value=pad_color)
    resized = cv2.resize(padded, (size, size), interpolation=cv2.INTER_LINEAR)
    return resized



# --------------------- 工具函数 ---------------------
def resize_pad_square_v1(img, size=256, pad_color=(0, 0, 0)):
    """
    将图像填充为正方形后 resize
    先转 float32 再插值，避免 uint8 精度截断导致的清晰度损失，最后转回 uint8。
    """
    if img is None:
        return None
    h, w = img.shape[:2]
    max_side = max(h, w)
    pad_top = (max_side - h) // 2
    pad_bottom = max_side - h - pad_top
    pad_left = (max_side - w) // 2
    pad_right = max_side - w - pad_left
    # 转 float32 进行插值，保留更多中间精度
    img_f = img.astype(np.float32)
    pad_color_f = tuple(float(c) for c in pad_color)
    padded = cv2.copyMakeBorder(img_f, pad_top, pad_bottom, pad_left, pad_right,
                                cv2.BORDER_CONSTANT, value=pad_color_f)
    resized = cv2.resize(padded, (size, size), interpolation=cv2.INTER_LINEAR)
    return np.clip(resized, 0, 255).astype(np.uint8)

def resize_pad_square_v2(img, size=256, pad_color=(0, 0, 0)):
    """
    高质量版本：先等比缩放到目标尺寸，再填充为正方形。
    与 v1 的区别：
      - v1: 先 pad 成大正方形 -> 再缩小（有效像素被稀释，清晰度损失大）
      - v2: 先等比缩放到 size 范围内 -> 再 pad 补齐（有效像素占比最大化）
    使用两阶段缩放避免一次性大幅缩小带来的细节丢失。
    """
    if img is None:
        return None
    h, w = img.shape[:2]

    # 1. 计算等比缩放比例，使长边 == size
    scale = size / max(h, w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    # 2. 大幅缩小时使用两阶段缩放，保留更多细节
    if scale < 0.5:
        # 第一阶段：先缩到 2 倍目标大小（INTER_AREA 抗锯齿）
        mid_w = new_w * 2
        mid_h = new_h * 2
        img = cv2.resize(img, (mid_w, mid_h), interpolation=cv2.INTER_AREA)

    # 3. 最终缩放
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    resized = cv2.resize(img, (new_w, new_h), interpolation=interpolation)

    # 4. 居中填充到 size x size
    pad_top = (size - new_h) // 2
    pad_bottom = size - new_h - pad_top
    pad_left = (size - new_w) // 2
    pad_right = size - new_w - pad_left
    result = cv2.copyMakeBorder(resized, pad_top, pad_bottom, pad_left, pad_right,
                                cv2.BORDER_CONSTANT, value=pad_color)
    return result
