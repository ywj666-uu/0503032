#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
人脸增强模块
使用GFPGAN进行人脸修复和增强
"""

import os
import sys
from pathlib import Path
from typing import Optional, Union, Tuple, Dict, List

import numpy as np
from PIL import Image
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import FACE_ENHANCE_CONFIG, RESTORATION_CONFIG, MODELS_DIR


class FaceDetector:
    """人脸检测器"""
    
    def __init__(self):
        self.face_cascade = None
        self.eye_cascade = None
        self.dnn_net = None
        self._initialized = False
    
    def initialize(self):
        """初始化人脸检测器"""
        if self._initialized:
            return
        
        print("初始化人脸检测器...")
        
        try:
            prototxt = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            eye_prototxt = os.path.join(cv2.data.haarcascades, "haarcascade_eye.xml")
            
            if os.path.exists(prototxt):
                self.face_cascade = cv2.CascadeClassifier(prototxt)
            
            if os.path.exists(eye_prototxt):
                self.eye_cascade = cv2.CascadeClassifier(eye_prototxt)
            
            self._initialized = True
            print("人脸检测器初始化完成!")
            
        except Exception as e:
            print(f"人脸检测器初始化警告: {e}")
    
    def detect(
        self,
        image: np.ndarray,
        min_size: Tuple[int, int] = (30, 30),
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
    ) -> List[Dict]:
        """
        检测人脸
        
        Args:
            image: 输入图像 (BGR格式)
            min_size: 最小人脸尺寸
            scale_factor: 缩放因子
            min_neighbors: 最小邻居数
            
        Returns:
            检测结果列表，每个元素包含:
            - bbox: (x, y, w, h)
            - confidence: 置信度
            - landmarks: 特征点（可选）
        """
        if not self._initialized:
            self.initialize()
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        results = []
        
        if self.face_cascade is not None:
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=scale_factor,
                minNeighbors=min_neighbors,
                minSize=min_size,
            )
            
            for (x, y, w, h) in faces:
                face_info = {
                    "bbox": (int(x), int(y), int(w), int(h)),
                    "confidence": 1.0,
                    "landmarks": None,
                }
                
                if self.eye_cascade is not None:
                    roi_gray = gray[y:y + h, x:x + w]
                    eyes = self.eye_cascade.detectMultiScale(roi_gray)
                    if len(eyes) >= 2:
                        landmarks = []
                        for (ex, ey, ew, eh) in eyes[:2]:
                            landmarks.append((x + ex + ew // 2, y + ey + eh // 2))
                        face_info["landmarks"] = landmarks
                
                results.append(face_info)
        
        if not results:
            print("警告: 未检测到人脸，将使用整张图像")
            h, w = image.shape[:2]
            results.append({
                "bbox": (0, 0, w, h),
                "confidence": 0.5,
                "landmarks": None,
            })
        
        print(f"检测到 {len(results)} 张人脸")
        return results
    
    def align_face(
        self,
        image: np.ndarray,
        face_info: Dict,
        desired_size: int = 512,
        desired_left_eye: Tuple[float, float] = (0.35, 0.35),
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        人脸对齐
        
        Args:
            image: 输入图像 (BGR格式)
            face_info: 人脸检测结果
            desired_size: 期望输出尺寸
            desired_left_eye: 期望左眼位置（比例）
            
        Returns:
            (对齐后的人脸, 变换矩阵)
        """
        bbox = face_info["bbox"]
        landmarks = face_info.get("landmarks")
        
        x, y, w, h = bbox
        center_x = x + w // 2
        center_y = y + h // 2
        
        desired_face_width = desired_size * (1.0 - 2 * desired_left_eye[0])
        scale = desired_face_width / w if w > 0 else 1.0
        
        if landmarks and len(landmarks) >= 2:
            left_eye = landmarks[0]
            right_eye = landmarks[1]
            
            if left_eye[0] > right_eye[0]:
                left_eye, right_eye = right_eye, left_eye
            
            dY = right_eye[1] - left_eye[1]
            dX = right_eye[0] - left_eye[0]
            angle = np.degrees(np.arctan2(dY, dX)) - 180
            
            desired_right_eye_x = 1.0 - desired_left_eye[0]
            
            dist = np.sqrt((dX ** 2) + (dY ** 2))
            desired_dist = (desired_right_eye_x - desired_left_eye[0]) * desired_size
            scale = desired_dist / dist if dist > 0 else scale
            
            eyes_center = (
                (left_eye[0] + right_eye[0]) // 2,
                (left_eye[1] + right_eye[1]) // 2,
            )
        else:
            angle = 0
            eyes_center = (center_x, center_y)
        
        M = cv2.getRotationMatrix2D(eyes_center, angle, scale)
        
        tX = desired_size * 0.5
        tY = desired_size * desired_left_eye[1]
        M[0, 2] += (tX - eyes_center[0])
        M[1, 2] += (tY - eyes_center[1])
        
        (w, h) = (desired_size, desired_size)
        output = cv2.warpAffine(
            image, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(128, 128, 128),
        )
        
        return output, M


class FaceEnhancer:
    """人脸增强器 - 使用GFPGAN"""
    
    def __init__(self, config: Dict = None):
        self.config = config or FACE_ENHANCE_CONFIG.copy()
        self.restoration_config = RESTORATION_CONFIG.copy()
        self.gfpgan_model = None
        self.face_detector = FaceDetector()
        self._initialized = False
    
    def initialize(self):
        """初始化GFPGAN模型"""
        if self._initialized:
            return
        
        print("初始化人脸增强器...")
        
        model_name = self.restoration_config.get("gfpgan_model", "GFPGANv1.4")
        
        try:
            from gfpgan import GFPGANer
            
            upscale = self.config.get("upscale", 2)
            face_size = self.config.get("face_size", 512)
            arch = "clean"
            channel_multiplier = 2
            
            if "1.3" in model_name:
                arch = "original"
                channel_multiplier = 1
            
            bg_upsampler = None
            if self.restoration_config.get("bg_upsampler") and self.restoration_config.get("use_realesrgan", True):
                try:
                    from realesrgan import RealESRGANer
                    from basicsr.archs.rrdbnet_arch import RRDBNet
                    
                    bg_model = RRDBNet(
                        num_in_ch=3,
                        num_out_ch=3,
                        num_feat=64,
                        num_block=23,
                        num_grow_ch=32,
                        scale=4,
                    )
                    bg_upsampler = RealESRGANer(
                        scale=4,
                        model_path="RealESRGAN_x4plus",
                        model=bg_model,
                        pre_pad=0,
                        half=False,
                    )
                except Exception as e:
                    print(f"背景上采样器初始化失败: {e}")
                    bg_upsampler = None
            
            self.gfpgan_model = GFPGANer(
                model_path=model_name,
                upscale=upscale,
                arch=arch,
                channel_multiplier=channel_multiplier,
                bg_upsampler=bg_upsampler,
            )
            
            self._initialized = True
            print(f"GFPGAN模型 ({model_name}) 初始化成功! 缩放比例: {upscale}x")
            
        except ImportError:
            print("GFPGAN未安装，将使用基础人脸增强方法")
            self.gfpgan_model = None
            self._initialized = True
        except Exception as e:
            print(f"GFPGAN初始化失败，将使用基础方法: {e}")
            self.gfpgan_model = None
            self._initialized = True
    
    def enhance(
        self,
        image: Union[str, np.ndarray, Image.Image],
        output_path: str = None,
        weight: float = None,
        only_face: bool = False,
    ) -> Dict:
        """
        增强人脸
        
        Args:
            image: 输入图像
            output_path: 输出路径（可选）
            weight: GFPGAN权重 (0-1)，越高修复效果越强
            only_face: 是否只返回人脸区域
            
        Returns:
            包含增强结果的字典:
            - enhanced_image: 增强后的完整图像
            - face_regions: 检测到的人脸区域列表
            - success: 是否成功
        """
        if not self._initialized:
            self.initialize()
        
        img = self._load_image(image)
        original_shape = img.shape
        print(f"原始图像尺寸: {original_shape[1]}x{original_shape[0]}")
        
        if weight is None:
            weight = self.config.get("weight", 0.5)
        
        face_regions = []
        enhanced_image = None
        
        if self.gfpgan_model is not None:
            try:
                print(f"使用GFPGAN进行人脸增强，权重: {weight}")
                
                img_bgr = img.copy()
                
                _, _, restored_img = self.gfpgan_model.enhance(
                    img_bgr,
                    has_aligned=False,
                    only_center_face=False,
                    paste_back=True,
                    weight=weight,
                )
                
                if restored_img is not None:
                    enhanced_image = restored_img
                    print(f"GFPGAN增强完成，输出尺寸: {enhanced_image.shape[1]}x{enhanced_image.shape[0]}")
                else:
                    print("GFPGAN未返回结果，使用基础方法")
                    enhanced_image = self._basic_enhance(img)
                    
            except Exception as e:
                print(f"GFPGAN处理失败: {e}，使用基础方法")
                enhanced_image = self._basic_enhance(img)
        else:
            print("使用基础人脸增强方法")
            enhanced_image = self._basic_enhance(img)
        
        self.face_detector.initialize()
        detected_faces = self.face_detector.detect(img)
        
        for i, face in enumerate(detected_faces):
            bbox = face["bbox"]
            x, y, w, h = bbox
            
            upscale = self.config.get("upscale", 1) if self.gfpgan_model else 1
            if enhanced_image is not None:
                scale_factor_h = enhanced_image.shape[0] / original_shape[0]
                scale_factor_w = enhanced_image.shape[1] / original_shape[1]
            else:
                scale_factor_h = scale_factor_w = 1
            
            scaled_bbox = (
                int(x * scale_factor_w),
                int(y * scale_factor_h),
                int(w * scale_factor_w),
                int(h * scale_factor_h),
            )
            
            face_region = None
            if enhanced_image is not None:
                sx, sy, sw, sh = scaled_bbox
                face_region = enhanced_image[sy:sy + sh, sx:sx + sw]
            
            face_regions.append({
                "index": i,
                "original_bbox": bbox,
                "enhanced_bbox": scaled_bbox,
                "confidence": face.get("confidence", 1.0),
                "face_region": face_region,
            })
        
        if output_path and enhanced_image is not None:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            cv2.imwrite(output_path, enhanced_image)
            print(f"增强结果已保存到: {output_path}")
        
        return {
            "enhanced_image": enhanced_image,
            "face_regions": face_regions,
            "success": enhanced_image is not None,
        }
    
    def _basic_enhance(self, image: np.ndarray) -> np.ndarray:
        """
        基础人脸增强方法（当GFPGAN不可用时使用）
        
        Args:
            image: 输入图像 (BGR格式)
            
        Returns:
            增强后的图像
        """
        print("执行基础人脸增强...")
        
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        lab = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        kernel = np.array([
            [-0.5, -0.5, -0.5],
            [-0.5, 5.0, -0.5],
            [-0.5, -0.5, -0.5],
        ])
        enhanced = cv2.filter2D(enhanced, -1, kernel)
        
        upscale = self.config.get("upscale", 2)
        if upscale > 1:
            h, w = enhanced.shape[:2]
            enhanced = cv2.resize(
                enhanced,
                (w * upscale, h * upscale),
                interpolation=cv2.INTER_LANCZOS4,
            )
            print(f"基础超分辨率: {upscale}x")
        
        return enhanced
    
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
