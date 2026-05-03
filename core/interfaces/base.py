#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
核心接口定义
定义各层之间的通信协议和抽象基类
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Protocol, Union


class TaskStatus(Enum):
    """任务状态枚举"""
    PENDING = auto()
    RUNNING = auto()
    PAUSED = auto()
    CANCELLED = auto()
    FAILED = auto()
    COMPLETED = auto()


class ProcessingStep(Enum):
    """处理步骤枚举"""
    INITIALIZATION = "初始化"
    INPAINTING = "缺失补全"
    RESTORATION = "图像修复"
    FACE_ENHANCEMENT = "人脸增强"
    OCR_EXTRACTION = "文字提取"
    FINALIZATION = "完成"


@dataclass
class ProgressInfo:
    """进度信息数据类"""
    step: ProcessingStep
    progress: float
    message: str
    timestamp: datetime = field(default_factory=datetime.now)
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskResult:
    """任务结果数据类"""
    success: bool
    message: str
    data: Dict[str, Any] = field(default_factory=dict)
    error: Optional[Exception] = None
    warnings: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class ProcessingOptions:
    """处理选项数据类"""
    extract_text: bool = True
    restore_image: bool = True
    enhance_face: bool = True
    inpaint: bool = True
    save_comparison: bool = True
    
    ocr_engine: str = "paddleocr"
    restoration_model: str = "realesrgan"
    face_model: str = "gfpgan"
    inpaint_method: str = "telea"
    
    upscale: int = 2
    denoise_strength: float = 10.0
    gfpgan_weight: float = 0.5
    inpaint_radius: int = 5
    
    advanced: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ImageInfo:
    """图像信息数据类"""
    path: str
    width: int
    height: int
    channels: int = 3
    file_size: int = 0
    format: str = ""
    
    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height if self.height > 0 else 1.0
    
    @property
    def megapixels(self) -> float:
        return (self.width * self.height) / 1_000_000


@dataclass
class OCRResult:
    """OCR结果数据类"""
    text: str
    confidence: float
    boxes: List[List[Tuple[int, int]]] = field(default_factory=list)
    texts: List[str] = field(default_factory=list)
    confidences: List[float] = field(default_factory=list)
    engine: str = ""


@dataclass
class FaceRegion:
    """人脸区域数据类"""
    bbox: Tuple[int, int, int, int]
    confidence: float
    landmarks: Optional[List[Tuple[int, int]]] = None
    enhanced: bool = False


@dataclass
class ProcessingResult:
    """完整处理结果数据类"""
    original_path: str
    output_dir: str
    
    original_info: ImageInfo
    final_info: Optional[ImageInfo] = None
    
    ocr_result: Optional[OCRResult] = None
    face_regions: List[FaceRegion] = field(default_factory=list)
    
    steps_completed: Dict[str, bool] = field(default_factory=dict)
    output_paths: Dict[str, str] = field(default_factory=dict)
    
    success: bool = False
    error_message: str = ""
    warnings: List[str] = field(default_factory=list)
    
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    
    @property
    def duration(self) -> Optional[float]:
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return None


class CancellationToken:
    """取消令牌 - 用于控制可取消任务"""
    
    def __init__(self):
        self._cancelled: bool = False
        self._callbacks: List[Callable[[], None]] = []
    
    def cancel(self) -> None:
        """标记任务为已取消"""
        if not self._cancelled:
            self._cancelled = True
            for callback in self._callbacks:
                try:
                    callback()
                except Exception:
                    pass
    
    def is_cancelled(self) -> bool:
        """检查是否已取消"""
        return self._cancelled
    
    def throw_if_cancelled(self) -> None:
        """如果已取消则抛出异常"""
        if self._cancelled:
            raise TaskCancelledError("任务已被取消")
    
    def register_callback(self, callback: Callable[[], None]) -> None:
        """注册取消回调"""
        self._callbacks.append(callback)


class TaskCancelledError(Exception):
    """任务取消异常"""
    pass


class ModuleInitializationError(Exception):
    """模块初始化错误"""
    pass


class ProcessingError(Exception):
    """处理错误"""
    pass


class IProgressCallback(Protocol):
    """进度回调协议"""
    
    def on_progress(self, info: ProgressInfo) -> None:
        """进度更新回调"""
        ...
    
    def on_step_start(self, step: ProcessingStep) -> None:
        """步骤开始回调"""
        ...
    
    def on_step_complete(self, step: ProcessingStep, result: TaskResult) -> None:
        """步骤完成回调"""
        ...


class IProcessingService(ABC):
    """处理服务接口"""
    
    @abstractmethod
    def initialize(self) -> TaskResult:
        """初始化服务"""
        ...
    
    @abstractmethod
    def is_initialized(self) -> bool:
        """检查是否已初始化"""
        ...
    
    @abstractmethod
    def process_image(
        self,
        image_path: str,
        output_dir: str,
        options: ProcessingOptions,
        progress_callback: Optional[IProgressCallback] = None,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> ProcessingResult:
        """处理单张图像"""
        ...
    
    @abstractmethod
    def extract_text(
        self,
        image_path: str,
        options: ProcessingOptions,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> OCRResult:
        """仅提取文字"""
        ...
    
    @abstractmethod
    def get_capabilities(self) -> Dict[str, bool]:
        """获取服务能力"""
        ...


class IViewController(ABC):
    """视图控制器接口"""
    
    @abstractmethod
    def bind_view(self, view: Any) -> None:
        """绑定视图"""
        ...
    
    @abstractmethod
    def load_image(self, path: str) -> TaskResult:
        """加载图像"""
        ...
    
    @abstractmethod
    def start_processing(self) -> None:
        """开始处理"""
        ...
    
    @abstractmethod
    def cancel_processing(self) -> None:
        """取消处理"""
        ...
    
    @abstractmethod
    def get_current_image(self) -> Optional[ImageInfo]:
        """获取当前图像信息"""
        ...


class IMainView(Protocol):
    """主视图协议"""
    
    def show_image(self, image_data: Any, is_original: bool = True) -> None:
        """显示图像"""
        ...
    
    def update_progress(self, progress: float, message: str) -> None:
        """更新进度"""
        ...
    
    def show_ocr_result(self, text: str) -> None:
        """显示OCR结果"""
        ...
    
    def show_message(self, message: str, message_type: str = "info") -> None:
        """显示消息"""
        ...
    
    def set_processing_state(self, is_processing: bool) -> None:
        """设置处理状态"""
        ...
    
    def get_processing_options(self) -> ProcessingOptions:
        """获取处理选项"""
        ...
