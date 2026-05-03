#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
处理服务 - 整合所有模块，提供统一的处理接口
"""

import os
import sys
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import OUTPUT_DIR
from core.interfaces import (
    CancellationToken,
    FaceRegion,
    IProcessingService,
    IProgressCallback,
    ImageInfo,
    ModuleInitializationError,
    OCRResult,
    ProcessingError,
    ProcessingOptions,
    ProcessingResult,
    ProcessingStep,
    ProgressInfo,
    TaskCancelledError,
    TaskResult,
)
from models.events import EventBus, EventType, get_event_bus
from utils import load_image, save_image

from .module_wrappers import (
    FaceEnhancementWrapper,
    FallbackStrategy,
    InpaintingModuleWrapper,
    ModuleResult,
    OCRModuleWrapper,
    RestorationModuleWrapper,
)


class ProcessingService(IProcessingService):
    """处理服务实现"""
    
    _instance: Optional['ProcessingService'] = None
    
    def __new__(cls) -> 'ProcessingService':
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self._ocr_wrapper = OCRModuleWrapper()
        self._restoration_wrapper = RestorationModuleWrapper()
        self._face_wrapper = FaceEnhancementWrapper()
        self._inpainting_wrapper = InpaintingModuleWrapper()
        
        self._wrappers = [
            self._ocr_wrapper,
            self._restoration_wrapper,
            self._face_wrapper,
            self._inpainting_wrapper,
        ]
        
        self._event_bus: EventBus = get_event_bus()
        self._initialized = True
    
    def initialize(self) -> TaskResult:
        """
        初始化所有模块
        
        Returns:
            初始化结果
        """
        self._event_bus.publish_simple(
            EventType.INFO_MESSAGE,
            "正在初始化处理服务...",
        )
        
        all_success = True
        results = []
        
        for wrapper in self._wrappers:
            result = wrapper.initialize()
            results.append({
                "module": wrapper.name,
                "success": result.success,
                "message": result.message,
            })
            
            if not result.success:
                self._event_bus.publish_simple(
                    EventType.WARNING_ISSUED,
                    f"{wrapper.name} 初始化失败: {result.message}",
                )
        
        ready_count = sum(1 for w in self._wrappers if w.is_ready)
        total_count = len(self._wrappers)
        
        if ready_count == 0:
            self._event_bus.publish_simple(
                EventType.ERROR_OCCURRED,
                "所有模块初始化失败，系统功能将受限",
            )
            return TaskResult(
                success=False,
                message="所有模块初始化失败",
                data={"results": results},
            )
        
        if ready_count < total_count:
            self._event_bus.publish_simple(
                EventType.WARNING_ISSUED,
                f"部分模块初始化失败 ({ready_count}/{total_count})，部分功能将使用降级方案",
            )
        
        self._event_bus.publish_simple(
            EventType.INFO_MESSAGE,
            f"处理服务初始化完成，{ready_count}/{total_count} 模块就绪",
        )
        
        return TaskResult(
            success=True,
            message=f"处理服务初始化完成 ({ready_count}/{total_count} 模块就绪)",
            data={
                "ready_count": ready_count,
                "total_count": total_count,
                "results": results,
            },
        )
    
    def is_initialized(self) -> bool:
        """检查是否已初始化"""
        return any(w.is_ready for w in self._wrappers)
    
    def get_capabilities(self) -> Dict[str, bool]:
        """
        获取服务能力
        
        Returns:
            能力字典
        """
        return {
            "ocr": self._ocr_wrapper.is_ready,
            "ocr_with_fallback": self._ocr_wrapper.has_fallback,
            "restoration": self._restoration_wrapper.is_ready,
            "restoration_with_fallback": self._restoration_wrapper.has_fallback,
            "face_enhancement": self._face_wrapper.is_ready,
            "face_enhancement_with_fallback": self._face_wrapper.has_fallback,
            "inpainting": self._inpainting_wrapper.is_ready,
        }
    
    def process_image(
        self,
        image_path: str,
        output_dir: str,
        options: ProcessingOptions,
        progress_callback: Optional[IProgressCallback] = None,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> ProcessingResult:
        """
        处理单张图像
        
        Args:
            image_path: 输入图像路径
            output_dir: 输出目录
            options: 处理选项
            progress_callback: 进度回调
            cancellation_token: 取消令牌
            
        Returns:
            处理结果
        """
        start_time = datetime.now()
        
        result = ProcessingResult(
            original_path=image_path,
            output_dir=output_dir,
            original_info=ImageInfo(path=image_path, width=0, height=0),
            start_time=start_time,
        )
        
        try:
            self._check_cancellation(cancellation_token, "开始处理前")
            
            self._publish_progress(
                progress_callback,
                ProcessingStep.INITIALIZATION,
                0.05,
                "加载图像...",
            )
            
            original_img = load_image(image_path, mode="bgr")
            h, w = original_img.shape[:2]
            
            result.original_info = ImageInfo(
                path=image_path,
                width=w,
                height=h,
                channels=3 if len(original_img.shape) == 3 else 1,
                file_size=os.path.getsize(image_path) if os.path.exists(image_path) else 0,
                format=os.path.splitext(image_path)[1].lstrip(".").upper(),
            )
            
            self._event_bus.publish_simple(
                EventType.IMAGE_LOADED,
                {
                    "path": image_path,
                    "width": w,
                    "height": h,
                },
            )
            
            os.makedirs(output_dir, exist_ok=True)
            filename = os.path.basename(image_path)
            name, ext = os.path.splitext(filename)
            
            current_img = original_img.copy()
            output_paths: Dict[str, str] = {}
            
            if options.inpaint:
                self._check_cancellation(cancellation_token, "缺失补全前")
                
                self._publish_progress(
                    progress_callback,
                    ProcessingStep.INPAINTING,
                    0.15,
                    "检测并修复缺失区域...",
                )
                
                inpaint_result = self._inpainting_wrapper.execute(
                    current_img,
                    auto_detect=True,
                    options=options,
                    cancellation_token=cancellation_token,
                    fallback_strategy=FallbackStrategy.SKIP,
                )
                
                if inpaint_result.success and inpaint_result.data:
                    inpainted_img = inpaint_result.data.get("inpainted_image")
                    if inpainted_img is not None:
                        current_img = inpainted_img
                        
                        output_path = os.path.join(output_dir, f"{name}_inpainted{ext}")
                        save_image(current_img, output_path)
                        output_paths["inpainting"] = output_path
                        
                        result.steps_completed["inpainting"] = True
                        result.warnings.extend(inpaint_result.warnings)
                        
                        self._event_bus.publish_simple(
                            EventType.INPAINTING_COMPLETED,
                            {"path": output_path},
                        )
                else:
                    result.steps_completed["inpainting"] = False
                    if inpaint_result.error_message:
                        result.warnings.append(f"缺失补全跳过: {inpaint_result.error_message}")
            
            self._check_cancellation(cancellation_token, "图像修复前")
            
            if options.restore_image:
                self._publish_progress(
                    progress_callback,
                    ProcessingStep.RESTORATION,
                    0.35,
                    "执行图像画质修复...",
                )
                
                restoration_result = self._restoration_wrapper.execute(
                    current_img,
                    options=options,
                    cancellation_token=cancellation_token,
                    fallback_strategy=FallbackStrategy.BASIC_IMPLEMENTATION,
                )
                
                if restoration_result.success and restoration_result.data is not None:
                    current_img = restoration_result.data
                    
                    output_path = os.path.join(output_dir, f"{name}_restored{ext}")
                    save_image(current_img, output_path)
                    output_paths["restoration"] = output_path
                    
                    result.steps_completed["restoration"] = True
                    result.warnings.extend(restoration_result.warnings)
                    
                    self._event_bus.publish_simple(
                        EventType.RESTORATION_COMPLETED,
                        {"path": output_path},
                    )
                else:
                    result.steps_completed["restoration"] = False
                    if restoration_result.error_message:
                        result.warnings.append(f"图像修复失败: {restoration_result.error_message}")
            
            self._check_cancellation(cancellation_token, "人脸增强前")
            
            if options.enhance_face:
                self._publish_progress(
                    progress_callback,
                    ProcessingStep.FACE_ENHANCEMENT,
                    0.65,
                    "执行人脸增强...",
                )
                
                face_result = self._face_wrapper.execute(
                    current_img,
                    options=options,
                    cancellation_token=cancellation_token,
                    fallback_strategy=FallbackStrategy.BASIC_IMPLEMENTATION,
                )
                
                if face_result.success and face_result.data:
                    enhanced_img = face_result.data.get("enhanced_image")
                    if enhanced_img is not None:
                        current_img = enhanced_img
                        
                        output_path = os.path.join(output_dir, f"{name}_face_enhanced{ext}")
                        save_image(current_img, output_path)
                        output_paths["face_enhancement"] = output_path
                        
                        face_regions_data = face_result.data.get("face_regions", [])
                        face_regions = []
                        for fr in face_regions_data:
                            face_regions.append(FaceRegion(
                                bbox=fr.get("bbox", (0, 0, 0, 0)),
                                confidence=fr.get("confidence", 0.0),
                                landmarks=fr.get("landmarks"),
                                enhanced=True,
                            ))
                        result.face_regions = face_regions
                        
                        result.steps_completed["face_enhancement"] = True
                        result.warnings.extend(face_result.warnings)
                        
                        self._event_bus.publish_simple(
                            EventType.FACE_ENHANCEMENT_COMPLETED,
                            {
                                "path": output_path,
                                "face_count": len(face_regions),
                            },
                        )
                else:
                    result.steps_completed["face_enhancement"] = False
                    if face_result.error_message:
                        result.warnings.append(f"人脸增强失败: {face_result.error_message}")
            
            self._check_cancellation(cancellation_token, "文字提取前")
            
            if options.extract_text:
                self._publish_progress(
                    progress_callback,
                    ProcessingStep.OCR_EXTRACTION,
                    0.85,
                    "提取文字信息...",
                )
                
                ocr_result = self._ocr_wrapper.execute(
                    current_img,
                    engine_preference=options.ocr_engine,
                    cancellation_token=cancellation_token,
                    fallback_strategy=FallbackStrategy.BASIC_IMPLEMENTATION,
                )
                
                if ocr_result.success and ocr_result.data:
                    result.ocr_result = ocr_result.data
                    
                    if result.ocr_result.text.strip():
                        text_output_path = os.path.join(output_dir, f"{name}_ocr_result.txt")
                        with open(text_output_path, "w", encoding="utf-8") as f:
                            f.write("=" * 60 + "\n")
                            f.write("OCR文字识别结果\n")
                            f.write("=" * 60 + "\n\n")
                            f.write(f"输入图像: {filename}\n")
                            f.write(f"识别时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                            f.write(f"使用引擎: {result.ocr_result.engine}\n")
                            f.write(f"平均置信度: {result.ocr_result.confidence:.2f}\n\n")
                            f.write("-" * 60 + "\n")
                            f.write("提取的文字:\n")
                            f.write("-" * 60 + "\n")
                            f.write(result.ocr_result.text)
                        
                        output_paths["ocr_text"] = text_output_path
                    
                    result.steps_completed["ocr"] = True
                    result.warnings.extend(ocr_result.warnings)
                    
                    self._event_bus.publish_simple(
                        EventType.OCR_COMPLETED,
                        {
                            "text_length": len(result.ocr_result.text) if result.ocr_result else 0,
                            "engine": result.ocr_result.engine if result.ocr_result else "",
                        },
                    )
                else:
                    result.steps_completed["ocr"] = False
                    if ocr_result.error_message:
                        result.warnings.append(f"OCR提取失败: {ocr_result.error_message}")
            
            self._check_cancellation(cancellation_token, "保存结果前")
            
            self._publish_progress(
                progress_callback,
                ProcessingStep.FINALIZATION,
                0.95,
                "保存最终结果...",
            )
            
            final_output_path = os.path.join(output_dir, f"{name}_final{ext}")
            save_image(current_img, final_output_path)
            output_paths["final"] = final_output_path
            
            result.output_paths = output_paths
            result.success = True
            
            h, w = current_img.shape[:2]
            result.final_info = ImageInfo(
                path=final_output_path,
                width=w,
                height=h,
                channels=3 if len(current_img.shape) == 3 else 1,
            )
            
            self._publish_progress(
                progress_callback,
                ProcessingStep.FINALIZATION,
                1.0,
                "处理完成!",
            )
            
        except TaskCancelledError as e:
            result.success = False
            result.error_message = str(e)
            
            self._event_bus.publish_simple(
                EventType.PROCESSING_CANCELLED,
                {"error": str(e)},
            )
            
            self._publish_progress(
                progress_callback,
                ProcessingStep.FINALIZATION,
                0.0,
                f"处理已取消: {e}",
            )
            
        except Exception as e:
            result.success = False
            result.error_message = str(e)
            
            self._event_bus.publish_simple(
                EventType.PROCESSING_FAILED,
                {"error": str(e), "traceback": traceback.format_exc()},
            )
            
            self._publish_progress(
                progress_callback,
                ProcessingStep.FINALIZATION,
                0.0,
                f"处理失败: {e}",
            )
        
        finally:
            result.end_time = datetime.now()
        
        if result.success:
            self._event_bus.publish_simple(
                EventType.PROCESSING_COMPLETED,
                {
                    "output_dir": output_dir,
                    "final_path": result.output_paths.get("final"),
                    "duration_seconds": result.duration,
                },
            )
        
        return result
    
    def extract_text(
        self,
        image_path: str,
        options: ProcessingOptions,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> OCRResult:
        """
        仅提取文字
        
        Args:
            image_path: 输入图像路径
            options: 处理选项
            cancellation_token: 取消令牌
            
        Returns:
            OCR结果
        """
        img = load_image(image_path, mode="bgr")
        
        result = self._ocr_wrapper.execute(
            img,
            engine_preference=options.ocr_engine,
            cancellation_token=cancellation_token,
            fallback_strategy=FallbackStrategy.BASIC_IMPLEMENTATION,
        )
        
        if result.success and result.data:
            return result.data
        
        return OCRResult(
            text=f"[提取失败: {result.error_message}]",
            confidence=0.0,
            engine="error",
        )
    
    def _check_cancellation(
        self,
        cancellation_token: Optional[CancellationToken],
        context: str = "",
    ) -> None:
        """
        检查取消状态
        
        Args:
            cancellation_token: 取消令牌
            context: 上下文描述
            
        Raises:
            TaskCancelledError: 如果已取消
        """
        if cancellation_token and cancellation_token.is_cancelled():
            raise TaskCancelledError(f"操作已被取消 ({context})")
    
    def _publish_progress(
        self,
        progress_callback: Optional[IProgressCallback],
        step: ProcessingStep,
        progress: float,
        message: str,
    ) -> None:
        """
        发布进度更新
        
        Args:
            progress_callback: 进度回调
            step: 当前步骤
            progress: 进度 (0-1)
            message: 进度消息
        """
        info = ProgressInfo(
            step=step,
            progress=progress,
            message=message,
        )
        
        if progress_callback:
            try:
                progress_callback.on_progress(info)
            except Exception:
                pass
        
        self._event_bus.publish_simple(
            EventType.PROCESSING_PROGRESS,
            {
                "step": step.value if step else None,
                "progress": progress,
                "message": message,
            },
        )
