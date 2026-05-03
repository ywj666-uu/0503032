#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
事件系统 - 用于层间通信
实现发布-订阅模式
"""

import threading
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Any, Callable, Dict, Generic, List, Optional, Type, TypeVar


class EventType(Enum):
    """事件类型枚举"""
    APPLICATION_STARTED = auto()
    APPLICATION_CLOSING = auto()
    
    IMAGE_LOADED = auto()
    IMAGE_UNLOADED = auto()
    
    PROCESSING_STARTED = auto()
    PROCESSING_PROGRESS = auto()
    PROCESSING_PAUSED = auto()
    PROCESSING_RESUMED = auto()
    PROCESSING_CANCELLED = auto()
    PROCESSING_FAILED = auto()
    PROCESSING_COMPLETED = auto()
    
    STEP_STARTED = auto()
    STEP_PROGRESS = auto()
    STEP_COMPLETED = auto()
    STEP_FAILED = auto()
    
    OCR_COMPLETED = auto()
    RESTORATION_COMPLETED = auto()
    FACE_ENHANCEMENT_COMPLETED = auto()
    INPAINTING_COMPLETED = auto()
    
    RESULT_SAVED = auto()
    OUTPUT_DIR_OPENED = auto()
    
    ERROR_OCCURRED = auto()
    WARNING_ISSUED = auto()
    INFO_MESSAGE = auto()
    
    MODULE_INITIALIZED = auto()
    MODULE_INITIALIZATION_FAILED = auto()
    
    SETTINGS_CHANGED = auto()
    VIEW_STATE_CHANGED = auto()


T = TypeVar('T')


@dataclass
class Event(Generic[T]):
    """事件数据类"""
    event_type: EventType
    data: Optional[T] = None
    timestamp: datetime = field(default_factory=datetime.now)
    source: str = ""
    priority: int = 0
    
    def __post_init__(self):
        if isinstance(self.event_type, str):
            try:
                self.event_type = EventType[self.event_type]
            except KeyError:
                pass


class EventBus:
    """事件总线 - 实现发布-订阅模式"""
    
    _instance: Optional['EventBus'] = None
    _lock: threading.Lock = threading.Lock()
    
    def __new__(cls) -> 'EventBus':
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self._subscribers: Dict[EventType, List[Callable[[Event], None]]] = {}
        self._global_subscribers: List[Callable[[Event], None]] = []
        self._lock = threading.RLock()
        self._initialized = True
    
    def subscribe(
        self,
        event_type: EventType,
        callback: Callable[[Event], None],
    ) -> None:
        """
        订阅特定类型的事件
        
        Args:
            event_type: 事件类型
            callback: 回调函数
        """
        with self._lock:
            if event_type not in self._subscribers:
                self._subscribers[event_type] = []
            self._subscribers[event_type].append(callback)
    
    def subscribe_all(
        self,
        callback: Callable[[Event], None],
    ) -> None:
        """
        订阅所有事件
        
        Args:
            callback: 回调函数
        """
        with self._lock:
            self._global_subscribers.append(callback)
    
    def unsubscribe(
        self,
        event_type: EventType,
        callback: Callable[[Event], None],
    ) -> None:
        """
        取消订阅特定类型的事件
        
        Args:
            event_type: 事件类型
            callback: 回调函数
        """
        with self._lock:
            if event_type in self._subscribers:
                try:
                    self._subscribers[event_type].remove(callback)
                except ValueError:
                    pass
    
    def unsubscribe_all(
        self,
        callback: Callable[[Event], None],
    ) -> None:
        """
        取消订阅所有事件
        
        Args:
            callback: 回调函数
        """
        with self._lock:
            try:
                self._global_subscribers.remove(callback)
            except ValueError:
                pass
            
            for subscribers in self._subscribers.values():
                try:
                    subscribers.remove(callback)
                except ValueError:
                    pass
    
    def publish(self, event: Event) -> None:
        """
        发布事件
        
        Args:
            event: 事件对象
        """
        with self._lock:
            callbacks = []
            
            for callback in self._global_subscribers:
                callbacks.append(callback)
            
            if event.event_type in self._subscribers:
                for callback in self._subscribers[event.event_type]:
                    callbacks.append(callback)
        
        for callback in callbacks:
            try:
                callback(event)
            except Exception as e:
                import logging
                logging.warning(f"Event callback error: {e}")
    
    def publish_simple(
        self,
        event_type: EventType,
        data: Any = None,
        source: str = "",
    ) -> None:
        """
        简化的事件发布方法
        
        Args:
            event_type: 事件类型
            data: 事件数据
            source: 事件来源
        """
        event = Event(
            event_type=event_type,
            data=data,
            source=source,
        )
        self.publish(event)
    
    def clear(self) -> None:
        """清除所有订阅者"""
        with self._lock:
            self._subscribers.clear()
            self._global_subscribers.clear()


def get_event_bus() -> EventBus:
    """获取全局事件总线实例"""
    return EventBus()


class EventListener:
    """事件监听器基类 - 提供便捷的事件监听接口"""
    
    def __init__(self):
        self._event_bus = get_event_bus()
        self._registered_callbacks: Dict[EventType, List[Callable]] = {}
    
    def on(self, event_type: EventType, callback: Callable[[Event], None]) -> 'EventListener':
        """
        注册事件监听
        
        Args:
            event_type: 事件类型
            callback: 回调函数
            
        Returns:
            self，支持链式调用
        """
        self._event_bus.subscribe(event_type, callback)
        
        if event_type not in self._registered_callbacks:
            self._registered_callbacks[event_type] = []
        self._registered_callbacks[event_type].append(callback)
        
        return self
    
    def on_all(self, callback: Callable[[Event], None]) -> 'EventListener':
        """
        注册所有事件监听
        
        Args:
            callback: 回调函数
            
        Returns:
            self，支持链式调用
        """
        self._event_bus.subscribe_all(callback)
        return self
    
    def emit(self, event_type: EventType, data: Any = None, source: str = "") -> 'EventListener':
        """
        发射事件
        
        Args:
            event_type: 事件类型
            data: 事件数据
            source: 事件来源
            
        Returns:
            self，支持链式调用
        """
        self._event_bus.publish_simple(event_type, data, source)
        return self
    
    def dispose(self) -> None:
        """释放所有注册的事件监听"""
        for event_type, callbacks in self._registered_callbacks.items():
            for callback in callbacks:
                try:
                    self._event_bus.unsubscribe(event_type, callback)
                except Exception:
                    pass
        self._registered_callbacks.clear()
    
    def __enter__(self) -> 'EventListener':
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.dispose()


class AsyncEventPublisher:
    """异步事件发布器 - 在独立线程中发布事件"""
    
    def __init__(self, event_bus: EventBus = None):
        self._event_bus = event_bus or get_event_bus()
        self._executor: Optional[Any] = None
    
    def publish_async(self, event: Event) -> None:
        """
        异步发布事件
        
        Args:
            event: 事件对象
        """
        import concurrent.futures
        
        if self._executor is None:
            self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        
        self._executor.submit(self._publish_sync, event)
    
    def _publish_sync(self, event: Event) -> None:
        """同步发布事件"""
        try:
            self._event_bus.publish(event)
        except Exception as e:
            import logging
            logging.error(f"Async event publish error: {e}")
    
    def shutdown(self) -> None:
        """关闭执行器"""
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
