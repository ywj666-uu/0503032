#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
应用状态管理
"""

import threading
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Any, Dict, List, Optional, TypeVar, Generic

from core.interfaces import (
    ImageInfo,
    OCRResult,
    ProcessingOptions,
    ProcessingResult,
    TaskStatus,
)


T = TypeVar('T')


class ObservableProperty(Generic[T]):
    """可观察属性 - 值变化时通知观察者"""
    
    def __init__(self, initial_value: T = None):
        self._value: T = initial_value
        self._observers: List = []
        self._lock = threading.RLock()
    
    @property
    def value(self) -> T:
        return self._value
    
    @value.setter
    def value(self, new_value: T):
        with self._lock:
            old_value = self._value
            if old_value != new_value:
                self._value = new_value
                self._notify_observers(old_value, new_value)
    
    def subscribe(self, callback):
        """订阅值变化"""
        with self._lock:
            self._observers.append(callback)
    
    def unsubscribe(self, callback):
        """取消订阅"""
        with self._lock:
            try:
                self._observers.remove(callback)
            except ValueError:
                pass
    
    def _notify_observers(self, old_value: T, new_value: T):
        """通知观察者"""
        for callback in self._observers:
            try:
                callback(old_value, new_value)
            except Exception:
                pass


class ApplicationState:
    """应用状态管理类 - 单例模式"""
    
    _instance: Optional['ApplicationState'] = None
    _lock: threading.Lock = threading.Lock()
    
    def __new__(cls) -> 'ApplicationState':
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self._lock = threading.RLock()
        
        self.current_image_path: ObservableProperty[Optional[str]] = ObservableProperty(None)
        self.current_image_info: ObservableProperty[Optional[ImageInfo]] = ObservableProperty(None)
        
        self.processing_status: ObservableProperty[TaskStatus] = ObservableProperty(TaskStatus.PENDING)
        self.processing_progress: ObservableProperty[float] = ObservableProperty(0.0)
        self.processing_message: ObservableProperty[str] = ObservableProperty("就绪")
        self.current_processing_step: ObservableProperty[Optional[str]] = ObservableProperty(None)
        
        self.processing_options: ObservableProperty[ProcessingOptions] = ObservableProperty(ProcessingOptions())
        self.last_processing_result: ObservableProperty[Optional[ProcessingResult]] = ObservableProperty(None)
        self.last_ocr_result: ObservableProperty[Optional[OCRResult]] = ObservableProperty(None)
        
        self.is_initialized: ObservableProperty[bool] = ObservableProperty(False)
        self.initialization_errors: ObservableProperty[List[str]] = ObservableProperty([])
        
        self.output_directory: ObservableProperty[str] = ObservableProperty("")
        self.history: ObservableProperty[List[Dict[str, Any]]] = ObservableProperty([])
        
        self._initialized = True
    
    def reset(self) -> None:
        """重置应用状态"""
        with self._lock:
            self.current_image_path.value = None
            self.current_image_info.value = None
            
            self.processing_status.value = TaskStatus.PENDING
            self.processing_progress.value = 0.0
            self.processing_message.value = "就绪"
            self.current_processing_step.value = None
            
            self.last_processing_result.value = None
            self.last_ocr_result.value = None
    
    def to_dict(self) -> Dict[str, Any]:
        """将状态转换为字典"""
        with self._lock:
            return {
                "current_image_path": self.current_image_path.value,
                "current_image_info": (
                    self.current_image_info.value.__dict__ 
                    if self.current_image_info.value else None
                ),
                "processing_status": self.processing_status.value.name,
                "processing_progress": self.processing_progress.value,
                "processing_message": self.processing_message.value,
                "is_initialized": self.is_initialized.value,
                "output_directory": self.output_directory.value,
            }
    
    def add_to_history(self, item: Dict[str, Any]) -> None:
        """添加到历史记录"""
        with self._lock:
            history = self.history.value.copy()
            history.append({
                **item,
                "timestamp": datetime.now().isoformat(),
            })
            
            if len(history) > 100:
                history = history[-100:]
            
            self.history.value = history


def get_application_state() -> ApplicationState:
    """获取全局应用状态实例"""
    return ApplicationState()


class StateSnapshot:
    """状态快照 - 用于保存和恢复状态"""
    
    def __init__(self, state: ApplicationState):
        self._snapshot = state.to_dict()
    
    def restore(self, state: ApplicationState) -> None:
        """恢复状态"""
        pass
