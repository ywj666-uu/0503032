#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OCR文字信息提取模块
支持PaddleOCR和EasyOCR两种OCR引擎
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union

import numpy as np
from PIL import Image
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import OCR_CONFIG, TEMP_DIR


class OCREngine:
    """OCR引擎基类"""
    
    def __init__(self, use_gpu: bool = True):
        self.use_gpu = use_gpu
        self.engine = None
    
    def initialize(self):
        """初始化OCR引擎"""
        raise NotImplementedError
    
    def recognize(self, image: Union[str, np.ndarray, Image.Image]) -> List[Dict]:
        """
        识别图像中的文字
        
        Args:
            image: 图像路径、numpy数组或PIL Image对象
            
        Returns:
            识别结果列表，每个元素包含text, confidence, box等信息
        """
        raise NotImplementedError
    
    def _preprocess_image(self, image: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
        """
        图像预处理
        
        Args:
            image: 输入图像
            
        Returns:
            处理后的numpy数组 (BGR格式)
        """
        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"图像文件不存在: {image}")
            img = cv2.imread(image)
            if img is None:
                raise ValueError(f"无法读取图像: {image}")
            return img
        
        elif isinstance(image, Image.Image):
            img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            return img
        
        elif isinstance(image, np.ndarray):
            if len(image.shape) == 2:
                img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif len(image.shape) == 3 and image.shape[2] == 3:
                img = image
            else:
                raise ValueError(f"不支持的图像格式: {image.shape}")
            return img
        
        else:
            raise TypeError(f"不支持的图像类型: {type(image)}")
    
    def extract_text(self, results: List[Dict]) -> str:
        """
        从识别结果中提取纯文本
        
        Args:
            results: 识别结果列表
            
        Returns:
            合并后的文本字符串
        """
        texts = []
        for result in results:
            if "text" in result and result["confidence"] > 0.5:
                texts.append(result["text"])
        return "\n".join(texts)


class PaddleOCREngine(OCREngine):
    """PaddleOCR引擎实现"""
    
    def __init__(self, config: Dict = None):
        super().__init__(use_gpu=config.get("use_gpu", True) if config else True)
        self.config = config or OCR_CONFIG.copy()
        self.engine = None
    
    def initialize(self):
        """初始化PaddleOCR引擎"""
        try:
            from paddleocr import PaddleOCR
            
            print("正在初始化PaddleOCR引擎...")
            
            self.engine = PaddleOCR(
                use_angle_cls=True,
                lang="ch",
                use_gpu=self.config.get("use_gpu", True),
                det_db_thresh=self.config.get("det_db_thresh", 0.3),
                det_db_box_thresh=self.config.get("det_db_box_thresh", 0.5),
                det_db_unclip_ratio=self.config.get("det_db_unclip_ratio", 1.6),
                max_batch_size=self.config.get("max_batch_size", 10),
                use_dilation=self.config.get("use_dilation", True),
                show_log=False,
            )
            
            print("PaddleOCR引擎初始化成功!")
            
        except ImportError:
            raise ImportError(
                "PaddleOCR未安装，请运行: pip install paddlepaddle paddleocr"
            )
        except Exception as e:
            raise RuntimeError(f"PaddleOCR初始化失败: {e}")
    
    def recognize(self, image: Union[str, np.ndarray, Image.Image]) -> List[Dict]:
        """
        使用PaddleOCR识别文字
        
        Args:
            image: 输入图像
            
        Returns:
            识别结果列表
        """
        if self.engine is None:
            self.initialize()
        
        img = self._preprocess_image(image)
        
        try:
            result = self.engine.ocr(img, cls=True)
            
            results = []
            if result and result[0]:
                for line in result[0]:
                    box = line[0]
                    text = line[1][0]
                    confidence = line[1][1]
                    
                    results.append({
                        "text": text,
                        "confidence": confidence,
                        "box": box,
                        "box_type": "quadrilateral",
                    })
            
            return results
            
        except Exception as e:
            print(f"PaddleOCR识别失败: {e}")
            return []


class EasyOCREngine(OCREngine):
    """EasyOCR引擎实现"""
    
    def __init__(self, config: Dict = None):
        super().__init__(use_gpu=config.get("use_gpu", True) if config else True)
        self.config = config or OCR_CONFIG.copy()
        self.languages = self.config.get("languages", ["ch", "en"])
        self.engine = None
    
    def initialize(self):
        """初始化EasyOCR引擎"""
        try:
            import easyocr
            
            print("正在初始化EasyOCR引擎...")
            
            self.engine = easyocr.Reader(
                self.languages,
                gpu=self.config.get("use_gpu", True),
                verbose=False,
            )
            
            print("EasyOCR引擎初始化成功!")
            
        except ImportError:
            raise ImportError(
                "EasyOCR未安装，请运行: pip install easyocr"
            )
        except Exception as e:
            raise RuntimeError(f"EasyOCR初始化失败: {e}")
    
    def recognize(self, image: Union[str, np.ndarray, Image.Image]) -> List[Dict]:
        """
        使用EasyOCR识别文字
        
        Args:
            image: 输入图像
            
        Returns:
            识别结果列表
        """
        if self.engine is None:
            self.initialize()
        
        img = self._preprocess_image(image)
        
        try:
            result = self.engine.readtext(img)
            
            results = []
            for detection in result:
                box = detection[0]
                text = detection[1]
                confidence = detection[2]
                
                results.append({
                    "text": text,
                    "confidence": confidence,
                    "box": box,
                    "box_type": "quadrilateral",
                })
            
            return results
            
        except Exception as e:
            print(f"EasyOCR识别失败: {e}")
            return []


class OCRExtractor:
    """OCR文字提取器 - 统一接口"""
    
    def __init__(
        self,
        use_paddleocr: bool = True,
        use_easyocr: bool = False,
        config: Dict = None,
    ):
        """
        初始化OCR提取器
        
        Args:
            use_paddleocr: 是否使用PaddleOCR
            use_easyocr: 是否使用EasyOCR（作为备选）
            config: 配置字典
        """
        self.config = config or OCR_CONFIG.copy()
        self.engines = {}
        
        if use_paddleocr:
            self.engines["paddleocr"] = PaddleOCREngine(self.config)
        
        if use_easyocr:
            self.engines["easyocr"] = EasyOCREngine(self.config)
        
        if not self.engines:
            raise ValueError("至少需要启用一个OCR引擎")
    
    def extract(
        self,
        image: Union[str, np.ndarray, Image.Image],
        engine_name: str = None,
        return_full_result: bool = False,
    ) -> Union[str, Dict]:
        """
        提取图像中的文字
        
        Args:
            image: 输入图像
            engine_name: 指定使用的引擎名称（paddleocr或easyocr），None则使用所有可用引擎
            return_full_result: 是否返回完整结果（包含置信度、位置等信息）
            
        Returns:
            提取的文本或完整结果字典
        """
        results = {}
        all_texts = []
        
        if engine_name:
            if engine_name not in self.engines:
                raise ValueError(f"未知的OCR引擎: {engine_name}")
            engines_to_use = {engine_name: self.engines[engine_name]}
        else:
            engines_to_use = self.engines
        
        for name, engine in engines_to_use.items():
            try:
                result = engine.recognize(image)
                results[name] = result
                
                text = engine.extract_text(result)
                all_texts.append(text)
                
                print(f"{name}识别完成，找到{len(result)}个文本区域")
                
            except Exception as e:
                print(f"{name}识别失败: {e}")
                results[name] = []
                all_texts.append("")
        
        combined_text = "\n---\n".join(all_texts) if len(all_texts) > 1 else (all_texts[0] if all_texts else "")
        
        if return_full_result:
            return {
                "text": combined_text,
                "engines": results,
                "success": any(len(r) > 0 for r in results.values()),
            }
        else:
            return combined_text
    
    def get_engines(self) -> List[str]:
        """获取可用的引擎列表"""
        return list(self.engines.keys())
