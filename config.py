#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
老旧证件照信息提取与智能修复系统 - 配置文件
"""

import os
from pathlib import Path

# 项目基础路径
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
MODELS_DIR = BASE_DIR / "models"
TEMP_DIR = BASE_DIR / "temp"

# 确保目录存在
for dir_path in [OUTPUT_DIR, MODELS_DIR, TEMP_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# OCR配置
OCR_CONFIG = {
    "use_paddleocr": True,
    "use_easyocr": False,
    "languages": ["ch", "en"],
    "use_gpu": True,
    "det_db_thresh": 0.3,
    "det_db_box_thresh": 0.5,
    "det_db_unclip_ratio": 1.6,
    "max_batch_size": 10,
    "use_dilation": True,
    "det_model_dir": None,
    "rec_model_dir": None,
    "cls_model_dir": None,
}

# 图像修复配置
RESTORATION_CONFIG = {
    "upscale": 2,
    "use_gfpgan": True,
    "use_realesrgan": True,
    "gfpgan_model": "GFPGANv1.4",
    "realesrgan_model": "RealESRGAN_x4plus",
    "tile": 0,
    "tile_pad": 10,
    "pre_pad": 0,
    "half": False,
    "bg_upsampler": None,
}

# 人脸增强配置
FACE_ENHANCE_CONFIG = {
    "face_size": 512,
    "pad_blur": True,
    "upscale": 2,
    "weight": 0.5,
}

# 缺失补全配置
INPAINTING_CONFIG = {
    "method": "telea",
    "radius": 5,
    "use_deep_learning": False,
}

# 图像预处理配置
PREPROCESS_CONFIG = {
    "denoise": True,
    "denoise_strength": 10,
    "enhance_contrast": True,
    "contrast_alpha": 1.5,
    "contrast_beta": 0,
    "sharpen": True,
    "sharpen_strength": 1.5,
}

# 支持的图像格式
SUPPORTED_FORMATS = [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"]

# GUI配置
GUI_CONFIG = {
    "title": "老旧证件照信息提取与智能修复系统",
    "width": 1200,
    "height": 800,
    "theme": "dark",
    "appearance_mode": "dark",
    "color_theme": "blue",
}

# 日志配置
LOG_CONFIG = {
    "level": "INFO",
    "format": "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    "rotation": "10 MB",
    "retention": "7 days",
    "compression": "zip",
}
