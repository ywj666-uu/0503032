#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块封装器 - 封装底层模块调用，实现降级策略和异常处理
"""

import os
import sys
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, TypeVar, Union

import numpy as np

sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core.interfaces import (
    CancellationToken,
    ModuleInitializationError,
    OCRResult,
    ProcessingError,
    ProcessingOptions,
    TaskResult,
)
from models.events import EventBus, EventType, get_event_bus


T = TypeVar('T')


class ModuleStatus(Enum):
    """模块状态"""
    NOT_INITIALIZED = auto()
    INITIALIZING = auto()
    READY = auto()
    ERROR = auto()
    DISABLED = auto()


class FallbackStrategy(Enum):
    """降级策略"""
    NONE = auto()
    ALTERNATIVE_MODULE = auto()
    BASIC_IMPLEMENTATION = auto()
    SKIP = auto()


@dataclass
class ModuleResult:
    """模块执行结果"""
    success: bool
    data: Any = None
    error: Optional[Exception] = None
    error_message: str = ""
    used_fallback: bool = False
    fallback_strategy: Optional[FallbackStrategy] = None
    warnings: List[str] = field(default_factory=list)
    execution_time_ms: float = 0.0


class BaseModuleWrapper(ABC):
    """模块封装器基类"""
    
    def __init__(self, name: str):
        self._name = name
        self._status = ModuleStatus.NOT_INITIALIZED
        self._last_error: Optional[Exception] = None
        self._initialization_error: Optional[str] = None
        self._fallback_available: bool = False
        self._event_bus: EventBus = get_event_bus()
    
    @property
    def name(self) -> str:
        return self._name
    
    @property
    def status(self) -> ModuleStatus:
        return self._status
    
    @property
    def is_ready(self) -> bool:
        return self._status == ModuleStatus.READY
    
    @property
    def has_fallback(self) -> bool:
        return self._fallback_available
    
    @property
    def last_error(self) -> Optional[Exception]:
        return self._last_error
    
    @abstractmethod
    def _do_initialize(self) -> bool:
        """实际初始化逻辑 - 子类必须实现"""
        ...
    
    @abstractmethod
    def _do_execute(self, *args, **kwargs) -> Any:
        """实际执行逻辑 - 子类必须实现"""
        ...
    
    def _do_fallback(self, *args, **kwargs) -> Any:
        """降级执行逻辑 - 子类可以重写"""
        raise NotImplementedError("Fallback not implemented")
    
    def initialize(self) -> TaskResult:
        """
        初始化模块
        
        Returns:
            初始化结果
        """
        if self._status == ModuleStatus.READY:
            return TaskResult(
                success=True,
                message=f"模块 '{self._name}' 已初始化",
            )
        
        self._status = ModuleStatus.INITIALIZING
        
        try:
            self._event_bus.publish_simple(
                EventType.MODULE_INITIALIZED,
                {"module": self._name, "status": "initializing"},
            )
            
            start_time = datetime.now()
            
            if self._do_initialize():
                self._status = ModuleStatus.READY
                execution_time = (datetime.now() - start_time).total_seconds() * 1000
                
                self._event_bus.publish_simple(
                    EventType.MODULE_INITIALIZED,
                    {"module": self._name, "status": "ready", "time_ms": execution_time},
                )
                
                return TaskResult(
                    success=True,
                    message=f"模块 '{self._name}' 初始化成功",
                    data={"execution_time_ms": execution_time},
                )
            else:
                self._status = ModuleStatus.ERROR
                self._initialization_error = "初始化失败"
                
                return TaskResult(
                    success=False,
                    message=f"模块 '{self._name}' 初始化失败",
                    error=ModuleInitializationError(self._initialization_error),
                )
                
        except Exception as e:
            self._status = ModuleStatus.ERROR
            self._last_error = e
            self._initialization_error = str(e)
            
            self._event_bus.publish_simple(
                EventType.MODULE_INITIALIZATION_FAILED,
                {"module": self._name, "error": str(e)},
            )
            
            return TaskResult(
                success=False,
                message=f"模块 '{self._name}' 初始化失败: {e}",
                error=ModuleInitializationError(str(e)),
            )
    
    def execute(
        self,
        *args,
        fallback_strategy: FallbackStrategy = FallbackStrategy.BASIC_IMPLEMENTATION,
        cancellation_token: Optional[CancellationToken] = None,
        **kwargs,
    ) -> ModuleResult:
        """
        执行模块功能
        
        Args:
            *args: 位置参数
            fallback_strategy: 降级策略
            cancellation_token: 取消令牌
            **kwargs: 关键字参数
            
        Returns:
            执行结果
        """
        if cancellation_token and cancellation_token.is_cancelled():
            return ModuleResult(
                success=False,
                error=ProcessingError("操作已被取消"),
                error_message="操作已被取消",
            )
        
        if self._status != ModuleStatus.READY:
            if fallback_strategy != FallbackStrategy.SKIP and self._fallback_available:
                return self._execute_with_fallback(*args, fallback_strategy=fallback_strategy, **kwargs)
            
            return ModuleResult(
                success=False,
                error=ModuleInitializationError(f"模块 '{self._name}' 未初始化"),
                error_message=f"模块 '{self._name}' 未初始化",
            )
        
        start_time = datetime.now()
        
        try:
            result = self._do_execute(*args, cancellation_token=cancellation_token, **kwargs)
            
            execution_time = (datetime.now() - start_time).total_seconds() * 1000
            
            return ModuleResult(
                success=True,
                data=result,
                execution_time_ms=execution_time,
            )
            
        except Exception as e:
            self._last_error = e
            execution_time = (datetime.now() - start_time).total_seconds() * 1000
            
            if fallback_strategy != FallbackStrategy.SKIP and self._fallback_available:
                fallback_result = self._execute_with_fallback(
                    *args,
                    fallback_strategy=fallback_strategy,
                    **kwargs,
                )
                fallback_result.warnings.insert(0, f"主模块执行失败，使用降级方案: {e}")
                return fallback_result
            
            return ModuleResult(
                success=False,
                error=ProcessingError(str(e)),
                error_message=str(e),
                execution_time_ms=execution_time,
            )
    
    def _execute_with_fallback(
        self,
        *args,
        fallback_strategy: FallbackStrategy,
        **kwargs,
    ) -> ModuleResult:
        """使用降级方案执行"""
        start_time = datetime.now()
        
        try:
            result = self._do_fallback(*args, **kwargs)
            
            execution_time = (datetime.now() - start_time).total_seconds() * 1000
            
            return ModuleResult(
                success=True,
                data=result,
                used_fallback=True,
                fallback_strategy=fallback_strategy,
                warnings=[f"使用降级方案: {fallback_strategy.name}"],
                execution_time_ms=execution_time,
            )
            
        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds() * 1000
            
            return ModuleResult(
                success=False,
                error=ProcessingError(str(e)),
                error_message=f"降级方案也失败了: {e}",
                used_fallback=True,
                fallback_strategy=fallback_strategy,
                execution_time_ms=execution_time,
            )


class OCRModuleWrapper(BaseModuleWrapper):
    """OCR模块封装器"""
    
    def __init__(self):
        super().__init__("OCR")
        self._paddleocr_available: bool = False
        self._easyocr_available: bool = False
        self._paddleocr_engine = None
        self._easyocr_engine = None
        self._fallback_available = True
    
    def _do_initialize(self) -> bool:
        """初始化OCR引擎"""
        success = False
        
        try:
            from modules.ocr_module import PaddleOCREngine
            
            self._paddleocr_engine = PaddleOCREngine()
            self._paddleocr_engine.initialize()
            self._paddleocr_available = True
            success = True
            self._event_bus.publish_simple(
                EventType.INFO_MESSAGE,
                "PaddleOCR 初始化成功",
            )
        except ImportError as e:
            self._event_bus.publish_simple(
                EventType.WARNING_ISSUED,
                f"PaddleOCR 不可用: {e}",
            )
        except Exception as e:
            self._event_bus.publish_simple(
                EventType.WARNING_ISSUED,
                f"PaddleOCR 初始化失败: {e}",
            )
        
        try:
            from modules.ocr_module import EasyOCREngine
            
            self._easyocr_engine = EasyOCREngine()
            self._easyocr_engine.initialize()
            self._easyocr_available = True
            success = True
            self._event_bus.publish_simple(
                EventType.INFO_MESSAGE,
                "EasyOCR 初始化成功",
            )
        except ImportError as e:
            self._event_bus.publish_simple(
                EventType.WARNING_ISSUED,
                f"EasyOCR 不可用: {e}",
            )
        except Exception as e:
            self._event_bus.publish_simple(
                EventType.WARNING_ISSUED,
                f"EasyOCR 初始化失败: {e}",
            )
        
        return success
    
    def _do_execute(
        self,
        image: np.ndarray,
        engine_preference: str = "paddleocr",
        cancellation_token: Optional[CancellationToken] = None,
        **kwargs,
    ) -> OCRResult:
        """执行OCR识别"""
        if cancellation_token and cancellation_token.is_cancelled():
            raise ProcessingError("OCR识别已被取消")
        
        engine = None
        engine_name = ""
        
        if engine_preference == "paddleocr" and self._paddleocr_available:
            engine = self._paddleocr_engine
            engine_name = "paddleocr"
        elif self._easyocr_available:
            engine = self._easyocr_engine
            engine_name = "easyocr"
        elif self._paddleocr_available:
            engine = self._paddleocr_engine
            engine_name = "paddleocr"
        
        if engine is None:
            raise ProcessingError("没有可用的OCR引擎")
        
        results = engine.recognize(image)
        
        texts = []
        confidences = []
        boxes = []
        
        for result in results:
            if "text" in result:
                texts.append(result["text"])
            if "confidence" in result:
                confidences.append(result["confidence"])
            if "box" in result:
                boxes.append(result["box"])
        
        combined_text = "\n".join(texts) if texts else ""
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        return OCRResult(
            text=combined_text,
            confidence=avg_confidence,
            boxes=boxes,
            texts=texts,
            confidences=confidences,
            engine=engine_name,
        )
    
    def _do_fallback(self, image: np.ndarray, **kwargs) -> OCRResult:
        """降级方案 - 简单的文本检测（仅提示）"""
        return OCRResult(
            text="[OCR模块不可用，无法提取文字]",
            confidence=0.0,
            engine="fallback",
        )


class RestorationModuleWrapper(BaseModuleWrapper):
    """图像修复模块封装器"""
    
    def __init__(self):
        super().__init__("图像修复")
        self._realesrgan_available: bool = False
        self._restoration_pipeline = None
        self._fallback_available = True
    
    def _do_initialize(self) -> bool:
        """初始化修复模块"""
        try:
            from modules.restoration_module import RestorationPipeline
            
            self._restoration_pipeline = RestorationPipeline()
            self._restoration_pipeline.initialize()
            self._realesrgan_available = True
            
            self._event_bus.publish_simple(
                EventType.INFO_MESSAGE,
                "图像修复模块初始化成功",
            )
            
            return True
            
        except ImportError as e:
            self._event_bus.publish_simple(
                EventType.WARNING_ISSUED,
                f"高级修复模块不可用，将使用基础方法: {e}",
            )
            return False
        except Exception as e:
            self._event_bus.publish_simple(
                EventType.WARNING_ISSUED,
                f"高级修复模块初始化失败，将使用基础方法: {e}",
            )
            return False
    
    def _do_execute(
        self,
        image: np.ndarray,
        options: Optional[ProcessingOptions] = None,
        cancellation_token: Optional[CancellationToken] = None,
        **kwargs,
    ) -> np.ndarray:
        """执行图像修复"""
        if cancellation_token and cancellation_token.is_cancelled():
            raise ProcessingError("图像修复已被取消")
        
        if self._restoration_pipeline is not None:
            steps = {}
            if options:
                steps = {
                    "denoise": options.denoise_strength > 0,
                    "contrast_enhance": True,
                    "super_resolution": options.upscale > 1,
                }
            
            return self._restoration_pipeline.process(image, steps=steps)
        
        raise ProcessingError("修复模块不可用")
    
    def _do_fallback(
        self,
        image: np.ndarray,
        options: Optional[ProcessingOptions] = None,
        **kwargs,
    ) -> np.ndarray:
        """降级方案 - 使用OpenCV基础方法"""
        import cv2
        
        result = image.copy()
        
        if options and options.denoise_strength > 0:
            strength = min(options.denoise_strength, 30)
            if len(result.shape) == 3:
                result = cv2.fastNlMeansDenoisingColored(
                    result, None, strength, strength, 7, 21
                )
            else:
                result = cv2.fastNlMeansDenoising(
                    result, None, strength, 7, 21
                )
        
        lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        if options and options.upscale > 1:
            h, w = result.shape[:2]
            result = cv2.resize(
                result,
                (w * options.upscale, h * options.upscale),
                interpolation=cv2.INTER_LANCZOS4,
            )
        
        return result


class FaceEnhancementWrapper(BaseModuleWrapper):
    """人脸增强模块封装器"""
    
    def __init__(self):
        super().__init__("人脸增强")
        self._gfpgan_available: bool = False
        self._face_enhancer = None
        self._fallback_available = True
    
    def _do_initialize(self) -> bool:
        """初始化人脸增强模块"""
        try:
            from modules.face_enhancement import FaceEnhancer
            
            self._face_enhancer = FaceEnhancer()
            self._face_enhancer.initialize()
            self._gfpgan_available = True
            
            self._event_bus.publish_simple(
                EventType.INFO_MESSAGE,
                "人脸增强模块初始化成功",
            )
            
            return True
            
        except ImportError as e:
            self._event_bus.publish_simple(
                EventType.WARNING_ISSUED,
                f"GFPGAN不可用，将使用基础人脸增强: {e}",
            )
            return False
        except Exception as e:
            self._event_bus.publish_simple(
                EventType.WARNING_ISSUED,
                f"人脸增强模块初始化失败，将使用基础方法: {e}",
            )
            return False
    
    def _do_execute(
        self,
        image: np.ndarray,
        options: Optional[ProcessingOptions] = None,
        cancellation_token: Optional[CancellationToken] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """执行人脸增强"""
        if cancellation_token and cancellation_token.is_cancelled():
            raise ProcessingError("人脸增强已被取消")
        
        if self._face_enhancer is not None:
            weight = options.gfpgan_weight if options else 0.5
            result = self._face_enhancer.enhance(image, weight=weight)
            
            return {
                "enhanced_image": result.get("enhanced_image"),
                "face_regions": result.get("face_regions", []),
                "success": result.get("success", False),
            }
        
        raise ProcessingError("人脸增强模块不可用")
    
    def _do_fallback(
        self,
        image: np.ndarray,
        options: Optional[ProcessingOptions] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """降级方案 - 基础人脸增强"""
        import cv2
        
        result = image.copy()
        
        lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        lab = cv2.merge([l, a, b])
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        kernel = np.array([
            [-0.5, -0.5, -0.5],
            [-0.5, 5.0, -0.5],
            [-0.5, -0.5, -0.5],
        ])
        result = cv2.filter2D(result, -1, kernel)
        
        if options and options.upscale > 1:
            h, w = result.shape[:2]
            result = cv2.resize(
                result,
                (w * options.upscale, h * options.upscale),
                interpolation=cv2.INTER_LANCZOS4,
            )
        
        return {
            "enhanced_image": result,
            "face_regions": [],
            "success": True,
            "used_fallback": True,
        }


class InpaintingModuleWrapper(BaseModuleWrapper):
    """缺失补全模块封装器"""
    
    def __init__(self):
        super().__init__("缺失补全")
        self._inpainter = None
        self._mask_generator = None
        self._fallback_available = False
    
    def _do_initialize(self) -> bool:
        """初始化缺失补全模块"""
        try:
            from modules.inpainting_module import Inpainter, MaskGenerator
            
            self._inpainter = Inpainter()
            self._mask_generator = MaskGenerator()
            
            self._event_bus.publish_simple(
                EventType.INFO_MESSAGE,
                "缺失补全模块初始化成功",
            )
            
            return True
            
        except Exception as e:
            self._event_bus.publish_simple(
                EventType.WARNING_ISSUED,
                f"缺失补全模块初始化失败: {e}",
            )
            return False
    
    def _do_execute(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None,
        auto_detect: bool = True,
        options: Optional[ProcessingOptions] = None,
        cancellation_token: Optional[CancellationToken] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """执行缺失补全"""
        if cancellation_token and cancellation_token.is_cancelled():
            raise ProcessingError("缺失补全已被取消")
        
        if self._inpainter is None:
            raise ProcessingError("缺失补全模块不可用")
        
        method = options.inpaint_method if options else "telea"
        radius = options.inpaint_radius if options else 5
        
        result = self._inpainter.inpaint(
            image,
            mask=mask,
            method=method,
            radius=radius,
            auto_detect=auto_detect,
        )
        
        return {
            "inpainted_image": result.get("inpainted_image"),
            "mask": result.get("mask"),
            "method": result.get("method"),
            "success": result.get("success", False),
        }
