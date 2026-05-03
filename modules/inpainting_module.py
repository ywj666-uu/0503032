#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
缺失部分补全模块（图像修复）
用于修复图像中的划痕、污渍、缺失部分等
"""

import os
import sys
from pathlib import Path
from typing import Optional, Union, Tuple, Dict, List

import numpy as np
from PIL import Image
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import INPAINTING_CONFIG


class MaskGenerator:
    """遮罩生成器 - 用于自动检测需要修复的区域"""
    
    def __init__(self):
        pass
    
    def detect_scratches(
        self,
        image: np.ndarray,
        threshold: float = 30,
        min_area: int = 100,
    ) -> np.ndarray:
        """
        检测图像中的划痕
        
        Args:
            image: 输入图像 (BGR格式)
            threshold: 亮度差异阈值
            min_area: 最小区域面积
            
        Returns:
            遮罩图像（255表示需要修复的区域，0表示正常区域）
        """
        print("检测划痕区域...")
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        blurred = cv2.GaussianBlur(gray, (21, 21), 0)
        
        diff = cv2.absdiff(gray, blurred)
        
        _, binary = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.dilate(binary, kernel, iterations=2)
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        mask = np.zeros_like(gray)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                cv2.drawContours(mask, [contour], 0, 255, -1)
        
        scratch_count = len([c for c in contours if cv2.contourArea(c) > min_area])
        print(f"检测到 {scratch_count} 个划痕区域")
        
        return mask
    
    def detect_stains(
        self,
        image: np.ndarray,
        saturation_threshold: float = 50,
        min_area: int = 200,
    ) -> np.ndarray:
        """
        检测图像中的污渍/黄斑
        
        Args:
            image: 输入图像 (BGR格式)
            saturation_threshold: 饱和度阈值
            min_area: 最小区域面积
            
        Returns:
            遮罩图像
        """
        print("检测污渍区域...")
        
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        
        lower_yellow = np.array([15, 30, 50])
        upper_yellow = np.array([45, 255, 255])
        
        mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
        
        _, s_mask = cv2.threshold(s, saturation_threshold, 255, cv2.THRESH_BINARY)
        
        combined = cv2.bitwise_and(mask_yellow, s_mask)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        mask = np.zeros_like(h)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                cv2.drawContours(mask, [contour], 0, 255, -1)
        
        stain_count = len([c for c in contours if cv2.contourArea(c) > min_area])
        print(f"检测到 {stain_count} 个污渍区域")
        
        return mask
    
    def detect_dark_spots(
        self,
        image: np.ndarray,
        brightness_threshold: float = 80,
        min_area: int = 50,
    ) -> np.ndarray:
        """
        检测图像中的黑斑/霉点
        
        Args:
            image: 输入图像 (BGR格式)
            brightness_threshold: 亮度阈值
            min_area: 最小区域面积
            
        Returns:
            遮罩图像
        """
        print("检测黑斑/霉点区域...")
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        _, dark_mask = cv2.threshold(gray, brightness_threshold, 255, cv2.THRESH_BINARY_INV)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, kernel)
        
        contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        mask = np.zeros_like(gray)
        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area < area < 10000:
                cv2.drawContours(mask, [contour], 0, 255, -1)
        
        spot_count = len([c for c in contours if min_area < cv2.contourArea(c) < 10000])
        print(f"检测到 {spot_count} 个黑斑/霉点区域")
        
        return mask
    
    def generate_combined_mask(
        self,
        image: np.ndarray,
        detect_scratches: bool = True,
        detect_stains: bool = True,
        detect_dark_spots: bool = True,
    ) -> np.ndarray:
        """
        生成综合遮罩
        
        Args:
            image: 输入图像
            detect_scratches: 是否检测划痕
            detect_stains: 是否检测污渍
            detect_dark_spots: 是否检测黑斑
            
        Returns:
            综合遮罩图像
        """
        print("生成综合修复遮罩...")
        
        h, w = image.shape[:2]
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        
        if detect_scratches:
            scratch_mask = self.detect_scratches(image)
            combined_mask = cv2.bitwise_or(combined_mask, scratch_mask)
        
        if detect_stains:
            stain_mask = self.detect_stains(image)
            combined_mask = cv2.bitwise_or(combined_mask, stain_mask)
        
        if detect_dark_spots:
            dark_mask = self.detect_dark_spots(image)
            combined_mask = cv2.bitwise_or(combined_mask, dark_mask)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined_mask = cv2.dilate(combined_mask, kernel, iterations=1)
        
        repair_pixels = np.count_nonzero(combined_mask)
        total_pixels = h * w
        repair_ratio = repair_pixels / total_pixels * 100
        
        print(f"需要修复的像素数: {repair_pixels} ({repair_ratio:.2f}%)")
        
        return combined_mask


class Inpainter:
    """图像修复器"""
    
    def __init__(self, config: Dict = None):
        self.config = config or INPAINTING_CONFIG.copy()
        self.mask_generator = MaskGenerator()
    
    def inpaint(
        self,
        image: Union[str, np.ndarray, Image.Image],
        mask: Optional[Union[str, np.ndarray, Image.Image]] = None,
        method: str = None,
        radius: int = None,
        auto_detect: bool = True,
        detect_options: Dict = None,
    ) -> Dict:
        """
        修复图像
        
        Args:
            image: 输入图像
            mask: 遮罩图像（255表示需要修复的区域），如果为None且auto_detect=True则自动检测
            method: 修复方法 ('telea', 'ns')
            radius: 修复半径
            auto_detect: 是否自动检测需要修复的区域
            detect_options: 自动检测选项
            
        Returns:
            包含修复结果的字典:
            - inpainted_image: 修复后的图像
            - mask: 使用的遮罩
            - method: 使用的方法
            - success: 是否成功
        """
        if method is None:
            method = self.config.get("method", "telea")
        if radius is None:
            radius = self.config.get("radius", 5)
        
        img = self._load_image(image)
        original_shape = img.shape
        print(f"原始图像尺寸: {original_shape[1]}x{original_shape[0]}")
        
        if mask is None:
            if auto_detect:
                print("未提供遮罩，自动检测需要修复的区域...")
                detect_opts = detect_options or {}
                mask = self.mask_generator.generate_combined_mask(
                    img,
                    detect_scratches=detect_opts.get("detect_scratches", True),
                    detect_stains=detect_opts.get("detect_stains", True),
                    detect_dark_spots=detect_opts.get("detect_dark_spots", True),
                )
            else:
                raise ValueError("必须提供遮罩或启用自动检测 (auto_detect=True)")
        else:
            mask = self._load_mask(mask, original_shape[:2])
        
        if np.count_nonzero(mask) == 0:
            print("警告: 遮罩为空，无需修复")
            return {
                "inpainted_image": img,
                "mask": mask,
                "method": method,
                "success": True,
                "message": "遮罩为空，无需修复",
            }
        
        print(f"使用 {method.upper()} 方法进行修复，半径: {radius}")
        
        if method == "telea":
            inpaint_method = cv2.INPAINT_TELEA
        elif method == "ns":
            inpaint_method = cv2.INPAINT_NS
        else:
            print(f"未知的修复方法: {method}，使用TELEA")
            inpaint_method = cv2.INPAINT_TELEA
        
        try:
            inpainted = cv2.inpaint(img, mask, radius, inpaint_method)
            print("图像修复完成!")
            
            return {
                "inpainted_image": inpainted,
                "mask": mask,
                "method": method,
                "success": True,
            }
            
        except Exception as e:
            print(f"修复失败: {e}")
            return {
                "inpainted_image": img,
                "mask": mask,
                "method": method,
                "success": False,
                "error": str(e),
            }
    
    def inpaint_region(
        self,
        image: Union[str, np.ndarray, Image.Image],
        bbox: Tuple[int, int, int, int],
        method: str = "telea",
        radius: int = 5,
    ) -> Dict:
        """
        修复指定区域
        
        Args:
            image: 输入图像
            bbox: 边界框 (x, y, w, h)
            method: 修复方法
            radius: 修复半径
            
        Returns:
            修复结果字典
        """
        img = self._load_image(image)
        h, w = img.shape[:2]
        
        x, y, bw, bh = bbox
        
        x = max(0, x)
        y = max(0, y)
        bw = min(bw, w - x)
        bh = min(bh, h - y)
        
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[y:y + bh, x:x + bw] = 255
        
        print(f"修复区域: ({x}, {y}) 尺寸: {bw}x{bh}")
        
        return self.inpaint(img, mask, method, radius, auto_detect=False)
    
    def _load_image(self, image: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
        """加载图像为BGR格式"""
        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"图像文件不存在: {image}")
            img = cv2.imread(image)
            if img is None:
                raise ValueError(f"无法读取图像: {image}")
            return img
        
        elif isinstance(image, Image.Image):
            return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        elif isinstance(image, np.ndarray):
            return image.copy()
        
        raise TypeError(f"不支持的图像类型: {type(image)}")
    
    def _load_mask(
        self,
        mask: Union[str, np.ndarray, Image.Image],
        target_shape: Tuple[int, int],
    ) -> np.ndarray:
        """加载遮罩并调整到目标尺寸"""
        if isinstance(mask, str):
            if not os.path.exists(mask):
                raise FileNotFoundError(f"遮罩文件不存在: {mask}")
            mask_img = cv2.imread(mask, cv2.IMREAD_GRAYSCALE)
            if mask_img is None:
                raise ValueError(f"无法读取遮罩: {mask}")
        
        elif isinstance(mask, Image.Image):
            mask_img = cv2.cvtColor(np.array(mask), cv2.COLOR_RGB2GRAY)
        
        elif isinstance(mask, np.ndarray):
            if len(mask.shape) == 3:
                mask_img = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
            else:
                mask_img = mask.copy()
        else:
            raise TypeError(f"不支持的遮罩类型: {type(mask)}")
        
        if mask_img.shape[:2] != target_shape:
            mask_img = cv2.resize(
                mask_img,
                (target_shape[1], target_shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        
        _, mask_img = cv2.threshold(mask_img, 127, 255, cv2.THRESH_BINARY)
        
        return mask_img
