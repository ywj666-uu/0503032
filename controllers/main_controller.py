#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
主控制器 - 协调UI和业务逻辑
"""

import os
import sys
import threading
import traceback
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Type

import numpy as np

sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import OUTPUT_DIR
from core.interfaces import (
    CancellationToken,
    IViewController,
    ImageInfo,
    ProcessingOptions,
    ProcessingResult,
    ProcessingStep,
    ProgressInfo,
    TaskResult,
    TaskStatus,
)
from models.events import (
    Event,
    EventBus,
    EventListener,
    EventType,
    get_event_bus,
)
from models.state import ApplicationState, get_application_state
from services import (
    FunctionTask,
    ProcessingService,
    TaskManager,
    get_task_manager,
)
from utils import load_image


class MainController(IViewController):
    """主控制器实现"""
    
    def __init__(self):
        self._state: ApplicationState = get_application_state()
        self._event_bus: EventBus = get_event_bus()
        self._task_manager: TaskManager = get_task_manager()
        self._processing_service: ProcessingService = ProcessingService()
        
        self._view: Optional[Any] = None
        self._current_task_id: Optional[str] = None
        self._cancellation_token: Optional[CancellationToken] = None
        
        self._event_listener: EventListener = EventListener()
        self._setup_event_listeners()
        
        self._initialization_lock = threading.Lock()
        self._is_initializing = False
    
    def _setup_event_listeners(self) -> None:
        """设置事件监听器"""
        self._event_listener.on(
            EventType.PROCESSING_PROGRESS,
            self._on_processing_progress,
        )
        
        self._event_listener.on(
            EventType.PROCESSING_STARTED,
            self._on_processing_started,
        )
        
        self._event_listener.on(
            EventType.PROCESSING_COMPLETED,
            self._on_processing_completed,
        )
        
        self._event_listener.on(
            EventType.PROCESSING_FAILED,
            self._on_processing_failed,
        )
        
        self._event_listener.on(
            EventType.PROCESSING_CANCELLED,
            self._on_processing_cancelled,
        )
        
        self._event_listener.on(
            EventType.IMAGE_LOADED,
            self._on_image_loaded,
        )
    
    def bind_view(self, view: Any) -> None:
        """
        绑定视图
        
        Args:
            view: 视图对象
        """
        self._view = view
    
    def initialize_async(self, callback: Callable[[TaskResult], None] = None) -> None:
        """
        异步初始化系统
        
        Args:
            callback: 完成回调
        """
        with self._initialization_lock:
            if self._is_initializing:
                return
            self._is_initializing = True
        
        def do_initialize():
            try:
                result = self._processing_service.initialize()
                self._state.is_initialized.value = result.success
                
                if not result.success:
                    self._state.initialization_errors.value.append(result.message)
                
                if callback:
                    try:
                        callback(result)
                    except Exception:
                        pass
                
                return result
            finally:
                with self._initialization_lock:
                    self._is_initializing = False
        
        task = FunctionTask(
            func=do_initialize,
            name="初始化系统",
        )
        
        self._task_manager.submit(task)
    
    def load_image(self, path: str) -> TaskResult:
        """
        加载图像
        
        Args:
            path: 图像路径
            
        Returns:
            加载结果
        """
        try:
            if not os.path.exists(path):
                return TaskResult(
                    success=False,
                    message=f"文件不存在: {path}",
                )
            
            img = load_image(path, mode="bgr")
            h, w = img.shape[:2]
            
            self._state.current_image_path.value = path
            self._state.current_image_info.value = ImageInfo(
                path=path,
                width=w,
                height=h,
                channels=3 if len(img.shape) == 3 else 1,
                file_size=os.path.getsize(path),
            )
            
            self._event_bus.publish_simple(
                EventType.IMAGE_LOADED,
                {
                    "path": path,
                    "width": w,
                    "height": h,
                    "image": img,
                },
            )
            
            return TaskResult(
                success=True,
                message=f"成功加载图像: {os.path.basename(path)}",
                data={
                    "path": path,
                    "width": w,
                    "height": h,
                    "image": img,
                },
            )
            
        except Exception as e:
            return TaskResult(
                success=False,
                message=f"加载图像失败: {e}",
                error=e,
            )
    
    def start_processing(self) -> bool:
        """
        开始处理
        
        Returns:
            是否成功启动
        """
        if self._state.processing_status.value == TaskStatus.RUNNING:
            return False
        
        if self._state.current_image_path.value is None:
            return False
        
        image_path = self._state.current_image_path.value
        options = self._get_processing_options()
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(str(OUTPUT_DIR), timestamp)
        
        self._cancellation_token = CancellationToken()
        
        def process_func(cancellation_token: CancellationToken):
            try:
                result = self._processing_service.process_image(
                    image_path=image_path,
                    output_dir=output_dir,
                    options=options,
                    progress_callback=self._create_progress_callback(),
                    cancellation_token=cancellation_token,
                )
                
                if result.success:
                    self._state.last_processing_result.value = result
                    if result.ocr_result:
                        self._state.last_ocr_result.value = result.ocr_result
                
                return result
                
            except Exception as e:
                self._event_bus.publish_simple(
                    EventType.ERROR_OCCURRED,
                    {
                        "error": str(e),
                        "traceback": traceback.format_exc(),
                    },
                )
                raise
        
        def on_done(task_result: TaskResult):
            self._current_task_id = None
        
        task = FunctionTask(
            func=process_func,
            name=f"处理: {os.path.basename(image_path)}",
        )
        
        self._current_task_id = self._task_manager.submit(
            task,
            done_callback=on_done,
        )
        
        return True
    
    def cancel_processing(self) -> bool:
        """
        取消处理
        
        Returns:
            是否成功取消
        """
        if self._cancellation_token:
            self._cancellation_token.cancel()
        
        if self._current_task_id:
            return self._task_manager.cancel(self._current_task_id, wait=False)
        
        return False
    
    def get_current_image(self) -> Optional[ImageInfo]:
        """
        获取当前图像信息
        
        Returns:
            图像信息
        """
        return self._state.current_image_info.value
    
    def get_processing_status(self) -> TaskStatus:
        """
        获取处理状态
        
        Returns:
            任务状态
        """
        return self._state.processing_status.value
    
    def is_processing(self) -> bool:
        """
        是否正在处理
        
        Returns:
            是否正在处理
        """
        return self._state.processing_status.value == TaskStatus.RUNNING
    
    def get_last_result(self) -> Optional[ProcessingResult]:
        """
        获取上次处理结果
        
        Returns:
            处理结果
        """
        return self._state.last_processing_result.value
    
    def get_last_ocr_result(self) -> Optional[Any]:
        """
        获取上次OCR结果
        
        Returns:
            OCR结果
        """
        return self._state.last_ocr_result.value
    
    def reset(self) -> None:
        """重置状态"""
        self.cancel_processing()
        self._state.reset()
    
    def _get_processing_options(self) -> ProcessingOptions:
        """
        获取处理选项
        
        Returns:
            处理选项
        """
        if self._view and hasattr(self._view, 'get_processing_options'):
            return self._view.get_processing_options()
        
        return self._state.processing_options.value
    
    def _create_progress_callback(self) -> Any:
        """
        创建进度回调
        
        Returns:
            进度回调对象
        """
        class ProgressCallback:
            def __init__(self, controller: MainController):
                self._controller = controller
            
            def on_progress(self, info: ProgressInfo) -> None:
                self._controller._update_progress(info)
            
            def on_step_start(self, step: ProcessingStep) -> None:
                pass
            
            def on_step_complete(self, step: ProcessingStep, result: TaskResult) -> None:
                pass
        
        return ProgressCallback(self)
    
    def _update_progress(self, info: ProgressInfo) -> None:
        """
        更新进度
        
        Args:
            info: 进度信息
        """
        self._state.processing_progress.value = info.progress
        self._state.processing_message.value = info.message
        
        if info.step:
            self._state.current_processing_step.value = info.step.value
    
    def _on_processing_progress(self, event: Event) -> None:
        """处理进度更新事件"""
        data = event.data or {}
        progress = data.get("progress", 0.0)
        message = data.get("message", "")
        
        if self._view and hasattr(self._view, 'update_progress'):
            try:
                self._view.update_progress(progress, message)
            except Exception:
                pass
    
    def _on_processing_started(self, event: Event) -> None:
        """处理开始事件"""
        self._state.processing_status.value = TaskStatus.RUNNING
        
        if self._view and hasattr(self._view, 'set_processing_state'):
            try:
                self._view.set_processing_state(True)
            except Exception:
                pass
    
    def _on_processing_completed(self, event: Event) -> None:
        """处理完成事件"""
        self._state.processing_status.value = TaskStatus.COMPLETED
        
        data = event.data or {}
        output_dir = data.get("output_dir", "")
        
        if self._view:
            if hasattr(self._view, 'set_processing_state'):
                try:
                    self._view.set_processing_state(False)
                except Exception:
                    pass
            
            if hasattr(self._view, 'show_message'):
                try:
                    self._view.show_message("处理完成!", "info")
                except Exception:
                    pass
    
    def _on_processing_failed(self, event: Event) -> None:
        """处理失败事件"""
        self._state.processing_status.value = TaskStatus.FAILED
        
        data = event.data or {}
        error = data.get("error", "未知错误")
        
        if self._view:
            if hasattr(self._view, 'set_processing_state'):
                try:
                    self._view.set_processing_state(False)
                except Exception:
                    pass
            
            if hasattr(self._view, 'show_message'):
                try:
                    self._view.show_message(f"处理失败: {error}", "error")
                except Exception:
                    pass
    
    def _on_processing_cancelled(self, event: Event) -> None:
        """处理取消事件"""
        self._state.processing_status.value = TaskStatus.CANCELLED
        
        if self._view:
            if hasattr(self._view, 'set_processing_state'):
                try:
                    self._view.set_processing_state(False)
                except Exception:
                    pass
            
            if hasattr(self._view, 'show_message'):
                try:
                    self._view.show_message("处理已取消", "warning")
                except Exception:
                    pass
    
    def _on_image_loaded(self, event: Event) -> None:
        """图像加载事件"""
        data = event.data or {}
        path = data.get("path", "")
        
        if self._view and hasattr(self._view, 'show_image'):
            image = data.get("image")
            if image is not None:
                try:
                    self._view.show_image(image, is_original=True)
                except Exception:
                    pass
    
    def dispose(self) -> None:
        """释放资源"""
        self.cancel_processing()
        self._event_listener.dispose()
        self._task_manager.shutdown(wait=False)
    
    def __enter__(self) -> 'MainController':
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.dispose()


def get_main_controller() -> MainController:
    """获取主控制器实例"""
    return MainController()
