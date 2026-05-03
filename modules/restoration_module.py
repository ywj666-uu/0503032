#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图像画质修复模块
包含超分辨率、去噪、对比度增强等功能
"""

import os
import sys
from pathlib import Path
from typing import Optional, Union, Tuple, Dict, Any

import numpy as np
from PIL import Image
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import RESTORATION_CONFIG, PREPROCESS_CONFIG, MODELS_DIR


class ImageRestorer:
    """图像修复器基类"""
    
    def __init__(self, config: Dict = None):
        self.config = config or RESTORATION_CONFIG.copy()
        self.model = None
    
    def initialize(self):
        """初始化模型"""
        raise NotImplementedError
    
    def restore(self, image: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
        """
        修复图像
        
        Args:
            image: 输入图像
            
        Returns:
            修复后的图像
        """
        raise NotImplementedError
    
    def _preprocess_image(self, image: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
        """
        图像预处理
        
        Args:
            image: 输入图像
            
        Returns:
            处理后的numpy数组 (RGB格式)
        """
        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"图像文件不存在: {image}")
            img = cv2.imread(image)
            if img is None:
                raise ValueError(f"无法读取图像: {image}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return img
        
        elif isinstance(image, Image.Image):
            img = np.array(image)
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            return img
        
        elif isinstance(image, np.ndarray):
            if len(image.shape) == 2:
                img = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif len(image.shape) == 3 and image.shape[2] == 3:
                img = image
            elif len(image.shape) == 3 and image.shape[2] == 4:
                img = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
            else:
                raise ValueError(f"不支持的图像格式: {image.shape}")
            return img
        
        else:
            raise TypeError(f"不支持的图像类型: {type(image)}")
    
    def _save_image(self, image: np.ndarray, output_path: str):
        """
        保存图像
        
        Args:
            image: 输入图像 (RGB格式)
            output_path: 输出路径
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, img_bgr)
        print(f"图像已保存到: {output_path}")


class SuperResolutionRestorer(ImageRestorer):
    """超分辨率修复器 - 使用Real-ESRGAN"""
    
    def __init__(self, config: Dict = None):
        super().__init__(config)
        self.upsampler = None
        self.scale = self.config.get("upscale", 4)
    
    def initialize(self):
        """初始化Real-ESRGAN模型"""
        try:
            from realesrgan import RealESRGANer
            from basicsr.archs.rrdbnet_arch import RRDBNet
            
            print("正在初始化Real-ESRGAN超分辨率模型...")
            
            model_name = self.config.get("realesrgan_model", "RealESRGAN_x4plus")
            
            if model_name == "RealESRGAN_x4plus":
                model = RRDBNet(
                    num_in_ch=3,
                    num_out_ch=3,
                    num_feat=64,
                    num_block=23,
                    num_grow_ch=32,
                    scale=4,
                )
                netscale = 4
            elif model_name == "RealESRNet_x4plus":
                model = RRDBNet(
                    num_in_ch=3,
                    num_out_ch=3,
                    num_feat=64,
                    num_block=23,
                    num_grow_ch=32,
                    scale=4,
                )
                netscale = 4
            elif model_name == "RealESRGAN_x2plus":
                model = RRDBNet(
                    num_in_ch=3,
                    num_out_ch=3,
                    num_feat=64,
                    num_block=23,
                    num_grow_ch=32,
                    scale=2,
                )
                netscale = 2
            else:
                model = RRDBNet(
                    num_in_ch=3,
                    num_out_ch=3,
                    num_feat=64,
                    num_block=23,
                    num_grow_ch=32,
                    scale=4,
                )
                netscale = 4
            
            self.upsampler = RealESRGANer(
                scale=netscale,
                model_path=model_name,
                model=model,
                pre_pad=self.config.get("pre_pad", 0),
                half=self.config.get("half", False),
            )
            
            self.scale = netscale
            print(f"Real-ESRGAN模型初始化成功! 缩放比例: {netscale}x")
            
        except ImportError:
            raise ImportError(
                "Real-ESRGAN未安装，请运行: pip install realesrgan basicsr"
            )
        except Exception as e:
            print(f"Real-ESRGAN初始化失败，将使用OpenCV替代方案: {e}")
            self.upsampler = None
    
    def restore(self, image: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
        """
        超分辨率修复
        
        Args:
            image: 输入图像
            
        Returns:
            超分辨率后的图像
        """
        img = self._preprocess_image(image)
        
        if self.upsampler is not None:
            try:
                img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                
                print(f"执行Real-ESRGAN超分辨率，原始尺寸: {img.shape[1]}x{img.shape[0]}")
                
                output, _ = self.upsampler.enhance(
                    img_bgr,
                    outscale=self.scale,
                )
                
                output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
                print(f"超分辨率完成，输出尺寸: {output_rgb.shape[1]}x{output_rgb.shape[0]}")
                
                return output_rgb
                
            except Exception as e:
                print(f"Real-ESRGAN处理失败，使用OpenCV插值替代: {e}")
        
        return self._cv2_upscale(img)
    
    def _cv2_upscale(self, img: np.ndarray) -> np.ndarray:
        """
        使用OpenCV进行超分辨率（备用方案）
        
        Args:
            img: 输入图像 (RGB格式)
            
        Returns:
            超分辨率后的图像
        """
        print(f"使用OpenCV LANCZOS4插值进行{self.scale}x超分辨率...")
        
        h, w = img.shape[:2]
        new_h, new_w = h * self.scale, w * self.scale
        
        output = cv2.resize(
            img,
            (new_w, new_h),
            interpolation=cv2.INTER_LANCZOS4,
        )
        
        print(f"OpenCV超分辨率完成，输出尺寸: {new_w}x{new_h}")
        return output


class Denoiser:
    """图像去噪器"""
    
    def __init__(self, config: Dict = None):
        self.config = config or PREPROCESS_CONFIG.copy()
    
    def denoise(
        self,
        image: Union[str, np.ndarray, Image.Image],
        method: str = "nl_means",
        strength: float = None,
    ) -> np.ndarray:
        """
        图像去噪
        
        Args:
            image: 输入图像
            method: 去噪方法 ('nl_means', 'gaussian', 'median', 'bilateral')
            strength: 去噪强度
            
        Returns:
            去噪后的图像
        """
        if isinstance(image, str) or isinstance(image, Image.Image):
            img = self._preprocess_for_denoise(image)
        else:
            img = image.copy()
        
        if strength is None:
            strength = self.config.get("denoise_strength", 10)
        
        print(f"执行{method}去噪，强度: {strength}")
        
        if method == "nl_means":
            if len(img.shape) == 3:
                denoised = cv2.fastNlMeansDenoisingColored(
                    img,
                    None,
                    h=strength,
                    hColor=strength,
                    templateWindowSize=7,
                    searchWindowSize=21,
                )
            else:
                denoised = cv2.fastNlMeansDenoising(
                    img,
                    None,
                    h=strength,
                    templateWindowSize=7,
                    searchWindowSize=21,
                )
        
        elif method == "gaussian":
            denoised = cv2.GaussianBlur(img, (5, 5), strength / 10)
        
        elif method == "median":
            ksize = int(strength) // 2 * 2 + 1
            ksize = max(3, ksize)
            denoised = cv2.medianBlur(img, ksize)
        
        elif method == "bilateral":
            denoised = cv2.bilateralFilter(img, 9, strength, strength)
        
        else:
            print(f"未知的去噪方法: {method}，使用nl_means")
            return self.denoise(image, "nl_means", strength)
        
        return denoised
    
    def _preprocess_for_denoise(self, image: Union[str, Image.Image]) -> np.ndarray:
        """为去噪预处理图像"""
        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"图像文件不存在: {image}")
            img = cv2.imread(image)
            if img is None:
                raise ValueError(f"无法读取图像: {image}")
            return img
        
        elif isinstance(image, Image.Image):
            return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        raise TypeError(f"不支持的图像类型: {type(image)}")


class ImageEnhancer:
    """图像增强器"""
    
    def __init__(self, config: Dict = None):
        self.config = config or PREPROCESS_CONFIG.copy()
    
    def enhance_contrast(
        self,
        image: np.ndarray,
        alpha: float = None,
        beta: float = None,
        method: str = "clahe",
    ) -> np.ndarray:
        """
        增强对比度
        
        Args:
            image: 输入图像
            alpha: 对比度增益 (仅用于linear方法)
            beta: 亮度偏移 (仅用于linear方法)
            method: 增强方法 ('clahe', 'linear', 'histogram')
            
        Returns:
            增强后的图像
        """
        if alpha is None:
            alpha = self.config.get("contrast_alpha", 1.5)
        if beta is None:
            beta = self.config.get("contrast_beta", 0)
        
        print(f"执行对比度增强，方法: {method}")
        
        if method == "linear":
            enhanced = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        
        elif method == "histogram":
            if len(image.shape) == 3:
                ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
                ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
                enhanced = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
            else:
                enhanced = cv2.equalizeHist(image)
        
        elif method == "clahe":
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            if len(image.shape) == 3:
                ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
                ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
                enhanced = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
            else:
                enhanced = clahe.apply(image)
        
        else:
            print(f"未知的对比度增强方法: {method}，使用clahe")
            return self.enhance_contrast(image, alpha, beta, "clahe")
        
        return enhanced
    
    def sharpen(
        self,
        image: np.ndarray,
        strength: float = None,
    ) -> np.ndarray:
        """
        锐化图像
        
        Args:
            image: 输入图像
            strength: 锐化强度
            
        Returns:
            锐化后的图像
        """
        if strength is None:
            strength = self.config.get("sharpen_strength", 1.5)
        
        print(f"执行图像锐化，强度: {strength}")
        
        kernel = np.array([
            [-1, -1, -1],
            [-1, 8 + strength, -1],
            [-1, -1, -1],
        ]) / strength
        
        sharpened = cv2.filter2D(image, -1, kernel)
        
        return sharpened
    
    def color_correction(self, image: np.ndarray) -> np.ndarray:
        """
        色彩校正（针对老旧照片的褪色问题）
        
        Args:
            image: 输入图像
            
        Returns:
            色彩校正后的图像
        """
        print("执行色彩校正...")
        
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        a = clahe.apply(a)
        b = clahe.apply(b)
        
        corrected = cv2.merge([l, a, b])
        corrected = cv2.cvtColor(corrected, cv2.COLOR_LAB2BGR)
        
        return corrected


class RestorationPipeline:
    """完整的图像修复流水线"""
    
    def __init__(
        self,
        restoration_config: Dict = None,
        preprocess_config: Dict = None,
    ):
        """
        初始化修复流水线
        
        Args:
            restoration_config: 修复配置
            preprocess_config: 预处理配置
        """
        self.restoration_config = restoration_config or RESTORATION_CONFIG.copy()
        self.preprocess_config = preprocess_config or PREPROCESS_CONFIG.copy()
        
        self.sr_restorer = None
        self.denoiser = Denoiser(self.preprocess_config)
        self.enhancer = ImageEnhancer(self.preprocess_config)
        
        self._initialized = False
    
    def initialize(self):
        """初始化所有模型"""
        if self._initialized:
            return
        
        print("初始化图像修复流水线...")
        
        if self.restoration_config.get("use_realesrgan", True):
            self.sr_restorer = SuperResolutionRestorer(self.restoration_config)
            try:
                self.sr_restorer.initialize()
            except Exception as e:
                print(f"Real-ESRGAN初始化失败: {e}")
                self.sr_restorer = None
        
        self._initialized = True
        print("图像修复流水线初始化完成!")
    
    def process(
        self,
        image: Union[str, np.ndarray, Image.Image],
        output_path: str = None,
        steps: Dict = None,
    ) -> np.ndarray:
        """
        执行完整的图像修复流程
        
        Args:
            image: 输入图像
            output_path: 输出路径（可选）
            steps: 指定执行的步骤和参数
            
        Returns:
            修复后的图像
        """
        if not self._initialized:
            self.initialize()
        
        default_steps = {
            "denoise": True,
            "contrast_enhance": True,
            "sharpen": False,
            "color_correction": True,
            "super_resolution": True,
        }
        
        if steps:
            default_steps.update(steps)
        steps = default_steps
        
        img = self._load_image(image)
        original_shape = img.shape
        print(f"原始图像尺寸: {original_shape[1]}x{original_shape[0]}")
        
        if steps.get("denoise"):
            denoise_method = steps.get("denoise_method", "nl_means")
            denoise_strength = steps.get("denoise_strength")
            img = self.denoiser.denoise(img, denoise_method, denoise_strength)
        
        if steps.get("color_correction"):
            img = self.enhancer.color_correction(img)
        
        if steps.get("contrast_enhance"):
            contrast_method = steps.get("contrast_method", "clahe")
            img = self.enhancer.enhance_contrast(img, method=contrast_method)
        
        if steps.get("sharpen"):
            sharpen_strength = steps.get("sharpen_strength")
            img = self.enhancer.sharpen(img, sharpen_strength)
        
        if steps.get("super_resolution") and self.sr_restorer:
            img = self.sr_restorer.restore(img)
        
        print(f"修复完成，最终尺寸: {img.shape[1]}x{img.shape[0]}")
        
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            cv2.imwrite(output_path, img)
            print(f"结果已保存到: {output_path}")
        
        return img
    
    def _load_image(self, image: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
        """加载图像为BGR格式的numpy数组"""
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
