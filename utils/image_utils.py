#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图像工具函数
"""

import os
import sys
from pathlib import Path
from typing import Optional, Union, Tuple, List, Dict

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import SUPPORTED_FORMATS, OUTPUT_DIR


def load_image(
    path: Union[str, Path],
    mode: str = "rgb",
) -> np.ndarray:
    """
    加载图像
    
    Args:
        path: 图像路径
        mode: 输出模式 ('rgb', 'bgr', 'gray')
        
    Returns:
        numpy数组格式的图像
    """
    path = str(path)
    
    if not os.path.exists(path):
        raise FileNotFoundError(f"图像文件不存在: {path}")
    
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    
    if img is None:
        raise ValueError(f"无法读取图像: {path}")
    
    if len(img.shape) == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif img.shape[2] == 3:
            pass
        else:
            raise ValueError(f"不支持的图像通道数: {img.shape[2]}")
    
    if mode == "rgb":
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif mode == "bgr":
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif mode == "gray":
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"不支持的模式: {mode}")
    
    return img


def save_image(
    image: Union[np.ndarray, Image.Image],
    path: Union[str, Path],
    quality: int = 95,
) -> str:
    """
    保存图像
    
    Args:
        image: 输入图像 (numpy数组或PIL Image)
        path: 输出路径
        quality: JPEG质量 (0-100)
        
    Returns:
        保存的路径
    """
    path = str(path)
    
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    if isinstance(image, Image.Image):
        image.save(path, quality=quality)
        return path
    
    if isinstance(image, np.ndarray):
        if len(image.shape) == 3:
            if image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            elif image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
        
        ext = os.path.splitext(path)[1].lower()
        
        if ext in [".jpg", ".jpeg"]:
            cv2.imwrite(path, image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        elif ext == ".png":
            cv2.imwrite(path, image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        else:
            cv2.imwrite(path, image)
        
        return path
    
    raise TypeError(f"不支持的图像类型: {type(image)}")


def pil_to_cv2(image: Image.Image) -> np.ndarray:
    """
    PIL Image转OpenCV格式 (BGR)
    
    Args:
        image: PIL Image对象
        
    Returns:
        OpenCV格式的numpy数组
    """
    img = np.array(image)
    
    if len(img.shape) == 3:
        if img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)
    
    return img


def cv2_to_pil(image: np.ndarray) -> Image.Image:
    """
    OpenCV格式转PIL Image
    
    Args:
        image: OpenCV格式的numpy数组
        
    Returns:
        PIL Image对象
    """
    if len(image.shape) == 3:
        if image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
    
    return Image.fromarray(image)


def resize_image(
    image: np.ndarray,
    width: Optional[int] = None,
    height: Optional[int] = None,
    keep_aspect: bool = True,
    interpolation: int = cv2.INTER_LANCZOS4,
) -> np.ndarray:
    """
    调整图像大小
    
    Args:
        image: 输入图像
        width: 目标宽度
        height: 目标高度
        keep_aspect: 是否保持宽高比
        interpolation: 插值方法
        
    Returns:
        调整大小后的图像
    """
    h, w = image.shape[:2]
    
    if width is None and height is None:
        return image
    
    if keep_aspect:
        if width is not None and height is not None:
            scale_w = width / w
            scale_h = height / h
            scale = min(scale_w, scale_h)
            new_w = int(w * scale)
            new_h = int(h * scale)
        elif width is not None:
            scale = width / w
            new_w = width
            new_h = int(h * scale)
        else:
            scale = height / h
            new_w = int(w * scale)
            new_h = height
    else:
        new_w = width if width is not None else w
        new_h = height if height is not None else h
    
    return cv2.resize(image, (new_w, new_h), interpolation=interpolation)


def get_image_info(image: Union[str, np.ndarray, Image.Image]) -> Dict:
    """
    获取图像信息
    
    Args:
        image: 输入图像
        
    Returns:
        包含图像信息的字典
    """
    info = {}
    
    if isinstance(image, str):
        info["path"] = image
        info["file_size"] = os.path.getsize(image)
        img = cv2.imread(image)
        if img is not None:
            info["width"] = img.shape[1]
            info["height"] = img.shape[0]
            info["channels"] = img.shape[2] if len(img.shape) == 3 else 1
            info["aspect_ratio"] = img.shape[1] / img.shape[0]
    elif isinstance(image, np.ndarray):
        info["width"] = image.shape[1]
        info["height"] = image.shape[0]
        info["channels"] = image.shape[2] if len(image.shape) == 3 else 1
        info["aspect_ratio"] = image.shape[1] / image.shape[0]
        info["dtype"] = str(image.dtype)
    elif isinstance(image, Image.Image):
        info["width"], info["height"] = image.size
        info["mode"] = image.mode
        info["aspect_ratio"] = image.width / image.height
    
    return info


def draw_boxes(
    image: np.ndarray,
    boxes: List[Tuple],
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    labels: List[str] = None,
) -> np.ndarray:
    """
    在图像上绘制边界框
    
    Args:
        image: 输入图像 (BGR格式)
        boxes: 边界框列表 [(x1, y1, x2, y2) or (x, y, w, h)]
        color: 边框颜色 (BGR)
        thickness: 边框粗细
        labels: 标签列表
        
    Returns:
        绘制了边界框的图像
    """
    result = image.copy()
    
    for i, box in enumerate(boxes):
        if len(box) == 4:
            if box[2] > box[0] and box[3] > box[1]:
                x1, y1, x2, y2 = box
            else:
                x, y, w, h = box
                x1, y1, x2, y2 = x, y, x + w, y + h
        else:
            continue
        
        cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness)
        
        if labels and i < len(labels):
            label = labels[i]
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)
            
            cv2.rectangle(
                result,
                (x1, y1 - text_h - 10),
                (x1 + text_w, y1),
                color,
                -1,
            )
            cv2.putText(
                result,
                label,
                (x1, y1 - 5),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
            )
    
    return result


def draw_ocr_results(
    image: np.ndarray,
    ocr_results: List[Dict],
    draw_box: bool = True,
    draw_text: bool = True,
    box_color: Tuple[int, int, int] = (0, 255, 0),
    text_color: Tuple[int, int, int] = (255, 0, 0),
) -> np.ndarray:
    """
    在图像上绘制OCR结果
    
    Args:
        image: 输入图像 (BGR格式)
        ocr_results: OCR识别结果列表
        draw_box: 是否绘制边界框
        draw_text: 是否绘制文字
        box_color: 边框颜色
        text_color: 文字颜色
        
    Returns:
        绘制了OCR结果的图像
    """
    result = image.copy()
    
    for item in ocr_results:
        box = item.get("box", [])
        text = item.get("text", "")
        confidence = item.get("confidence", 0)
        
        if not box:
            continue
        
        if len(box) == 4:
            pts = np.array(box, np.int32)
            pts = pts.reshape((-1, 1, 2))
            
            if draw_box:
                cv2.polylines(result, [pts], True, box_color, 2)
            
            if draw_text and text:
                x, y = int(box[0][0]), int(box[0][1])
                label = f"{text} ({confidence:.2f})"
                
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                thickness = 2
                
                (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)
                
                cv2.rectangle(
                    result,
                    (x, y - text_h - 10),
                    (x + text_w, y),
                    box_color,
                    -1,
                )
                cv2.putText(
                    result,
                    label,
                    (x, y - 5),
                    font,
                    font_scale,
                    text_color,
                    thickness,
                )
    
    return result


def list_images_in_directory(
    directory: Union[str, Path],
    recursive: bool = False,
) -> List[str]:
    """
    列出目录中的所有图像文件
    
    Args:
        directory: 目录路径
        recursive: 是否递归搜索子目录
        
    Returns:
        图像文件路径列表
    """
    directory = str(directory)
    
    if not os.path.isdir(directory):
        raise NotADirectoryError(f"不是目录: {directory}")
    
    image_files = []
    
    if recursive:
        for root, _, files in os.walk(directory):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in SUPPORTED_FORMATS:
                    image_files.append(os.path.join(root, file))
    else:
        for file in os.listdir(directory):
            ext = os.path.splitext(file)[1].lower()
            if ext in SUPPORTED_FORMATS:
                image_files.append(os.path.join(directory, file))
    
    return sorted(image_files)


def create_comparison_image(
    images: List[np.ndarray],
    labels: List[str] = None,
    cols: int = 2,
    padding: int = 20,
    bg_color: Tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """
    创建对比图像（将多张图像拼接到一起）
    
    Args:
        images: 图像列表
        labels: 标签列表
        cols: 列数
        padding: 图像间距
        bg_color: 背景颜色
        
    Returns:
        拼接后的对比图像
    """
    if not images:
        raise ValueError("图像列表为空")
    
    n = len(images)
    rows = (n + cols - 1) // cols
    
    max_h = max(img.shape[0] for img in images)
    max_w = max(img.shape[1] for img in images)
    
    canvas_w = cols * (max_w + padding) + padding
    canvas_h = rows * (max_h + padding + 30) + padding
    
    canvas = np.full((canvas_h, canvas_w, 3), bg_color, dtype=np.uint8)
    
    for i, img in enumerate(images):
        row = i // cols
        col = i % cols
        
        x = padding + col * (max_w + padding)
        y = padding + row * (max_h + padding + 30)
        
        h, w = img.shape[:2]
        
        offset_x = (max_w - w) // 2
        offset_y = (max_h - h) // 2
        
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif img.shape[2] == 3:
            pass
        
        canvas[y + offset_y:y + offset_y + h, x + offset_x:x + offset_x + w] = img
        
        if labels and i < len(labels):
            label = labels[i]
            
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.7
            thickness = 2
            
            (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)
            
            text_x = x + (max_w - text_w) // 2
            text_y = y + max_h + padding + text_h + 5
            
            cv2.putText(
                canvas,
                label,
                (text_x, text_y),
                font,
                font_scale,
                (0, 0, 0),
                thickness,
            )
    
    return canvas
