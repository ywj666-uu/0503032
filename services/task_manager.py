#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
任务管理器 - 支持可取消的后台任务
使用 concurrent.futures 和 threading.Event 实现可靠的任务控制
"""

import concurrent.futures
import threading
import time
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Any, Callable, Dict, Generic, List, Optional, TypeVar, Union

from core.interfaces import (
    CancellationToken,
    ProgressInfo,
    TaskCancelledError,
    TaskResult,
    TaskStatus,
)
from models.events import EventBus, EventType, get_event_bus


T = TypeVar('T')


class TaskPriority(Enum):
    """任务优先级"""
    LOW = 0
    NORMAL = 1
    HIGH = 2
    CRITICAL = 3


@dataclass
class TaskInfo:
    """任务信息"""
    task_id: str
    name: str
    status: TaskStatus
    priority: TaskPriority
    progress: float = 0.0
    message: str = ""
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    result: Optional[Any] = None
    error: Optional[Exception] = None
    cancellation_token: Optional[CancellationToken] = None
    
    @property
    def duration(self) -> Optional[float]:
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return None


class ITask(ABC, Generic[T]):
    """任务接口"""
    
    @property
    @abstractmethod
    def task_id(self) -> str:
        """任务ID"""
        ...
    
    @property
    @abstractmethod
    def name(self) -> str:
        """任务名称"""
        ...
    
    @property
    @abstractmethod
    def status(self) -> TaskStatus:
        """任务状态"""
        ...
    
    @abstractmethod
    def run(self, cancellation_token: CancellationToken) -> T:
        """
        执行任务
        
        Args:
            cancellation_token: 取消令牌
            
        Returns:
            任务结果
        """
        ...
    
    @abstractmethod
    def cancel(self) -> None:
        """取消任务"""
        ...


class BaseTask(ITask[T]):
    """任务基类"""
    
    _task_counter: int = 0
    _counter_lock: threading.Lock = threading.Lock()
    
    def __init__(self, name: str, priority: TaskPriority = TaskPriority.NORMAL):
        with BaseTask._counter_lock:
            BaseTask._task_counter += 1
            self._task_id = f"task_{BaseTask._task_counter}_{int(time.time())}"
        
        self._name = name
        self._priority = priority
        self._status = TaskStatus.PENDING
        self._progress = 0.0
        self._message = ""
        self._cancellation_token: Optional[CancellationToken] = None
        self._progress_callbacks: List[Callable[[ProgressInfo], None]] = []
        self._status_callbacks: List[Callable[[TaskStatus], None]] = []
        self._event_bus: EventBus = get_event_bus()
    
    @property
    def task_id(self) -> str:
        return self._task_id
    
    @property
    def name(self) -> str:
        return self._name
    
    @property
    def status(self) -> TaskStatus:
        return self._status
    
    @property
    def progress(self) -> float:
        return self._progress
    
    @property
    def message(self) -> str:
        return self._message
    
    def set_status(self, status: TaskStatus) -> None:
        """设置任务状态"""
        old_status = self._status
        self._status = status
        
        for callback in self._status_callbacks:
            try:
                callback(status)
            except Exception:
                pass
        
        self._event_bus.publish_simple(
            EventType.VIEW_STATE_CHANGED,
            {
                "task_id": self._task_id,
                "old_status": old_status,
                "new_status": status,
            },
        )
    
    def set_progress(self, progress: float, message: str = "") -> None:
        """设置进度"""
        self._progress = max(0.0, min(1.0, progress))
        self._message = message
        
        info = ProgressInfo(
            step=None,
            progress=self._progress,
            message=message,
        )
        
        for callback in self._progress_callbacks:
            try:
                callback(info)
            except Exception:
                pass
        
        self._event_bus.publish_simple(
            EventType.PROCESSING_PROGRESS,
            {
                "task_id": self._task_id,
                "progress": self._progress,
                "message": message,
            },
        )
    
    def add_progress_callback(self, callback: Callable[[ProgressInfo], None]) -> None:
        """添加进度回调"""
        self._progress_callbacks.append(callback)
    
    def add_status_callback(self, callback: Callable[[TaskStatus], None]) -> None:
        """添加状态回调"""
        self._status_callbacks.append(callback)
    
    def run(self, cancellation_token: CancellationToken) -> T:
        """执行任务 - 子类必须重写此方法"""
        raise NotImplementedError("Subclasses must implement run()")
    
    def cancel(self) -> None:
        """取消任务"""
        if self._cancellation_token:
            self._cancellation_token.cancel()
        self.set_status(TaskStatus.CANCELLED)


class FunctionTask(BaseTask[T]):
    """函数任务 - 包装一个函数作为任务"""
    
    def __init__(
        self,
        func: Callable[..., T],
        name: str = "",
        args: tuple = (),
        kwargs: Dict = None,
        priority: TaskPriority = TaskPriority.NORMAL,
    ):
        super().__init__(name or func.__name__, priority)
        self._func = func
        self._args = args
        self._kwargs = kwargs or {}
    
    def run(self, cancellation_token: CancellationToken) -> T:
        """执行函数"""
        self._cancellation_token = cancellation_token
        self.set_status(TaskStatus.RUNNING)
        
        try:
            self.set_progress(0.0, f"开始执行: {self._name}")
            
            if 'cancellation_token' in self._func.__code__.co_varnames:
                self._kwargs['cancellation_token'] = cancellation_token
            
            result = self._func(*self._args, **self._kwargs)
            
            self.set_progress(1.0, "执行完成")
            self.set_status(TaskStatus.COMPLETED)
            
            return result
            
        except TaskCancelledError:
            self.set_status(TaskStatus.CANCELLED)
            raise
        except Exception as e:
            self.set_status(TaskStatus.FAILED)
            raise


class TaskManager:
    """任务管理器 - 管理和调度后台任务"""
    
    _instance: Optional['TaskManager'] = None
    _lock: threading.Lock = threading.Lock()
    
    def __new__(cls, max_workers: int = 4) -> 'TaskManager':
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance
    
    def __init__(self, max_workers: int = 4):
        if self._initialized:
            return
        
        self._max_workers = max_workers
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._tasks: Dict[str, TaskInfo] = {}
        self._futures: Dict[str, concurrent.futures.Future] = {}
        self._lock = threading.RLock()
        self._event_bus: EventBus = get_event_bus()
        self._initialized = True
    
    def _ensure_executor(self) -> None:
        """确保执行器已创建"""
        if self._executor is None:
            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=self._max_workers,
                thread_name_prefix="photo_restoration_",
            )
    
    def submit(
        self,
        task: ITask[T],
        progress_callback: Callable[[ProgressInfo], None] = None,
        status_callback: Callable[[TaskStatus], None] = None,
        done_callback: Callable[[TaskResult], None] = None,
    ) -> str:
        """
        提交任务
        
        Args:
            task: 任务对象
            progress_callback: 进度回调
            status_callback: 状态回调
            done_callback: 完成回调
            
        Returns:
            任务ID
        """
        self._ensure_executor()
        
        task_id = task.task_id
        cancellation_token = CancellationToken()
        
        with self._lock:
            task_info = TaskInfo(
                task_id=task_id,
                name=task.name,
                status=TaskStatus.PENDING,
                priority=TaskPriority.NORMAL,
                cancellation_token=cancellation_token,
            )
            self._tasks[task_id] = task_info
        
        if progress_callback:
            task.add_progress_callback(progress_callback)
        
        if status_callback:
            task.add_status_callback(status_callback)
        
        def wrapped_task():
            """包装任务，添加异常处理和状态管理"""
            task_info.start_time = datetime.now()
            
            try:
                result = task.run(cancellation_token)
                
                task_info.status = TaskStatus.COMPLETED
                task_info.result = result
                
                task_result = TaskResult(
                    success=True,
                    message=f"任务 '{task.name}' 完成",
                    data={"task_id": task_id, "result": result},
                )
                
                if done_callback:
                    try:
                        done_callback(task_result)
                    except Exception:
                        pass
                
                self._event_bus.publish_simple(
                    EventType.PROCESSING_COMPLETED,
                    {"task_id": task_id, "result": result},
                )
                
                return result
                
            except TaskCancelledError:
                task_info.status = TaskStatus.CANCELLED
                
                task_result = TaskResult(
                    success=False,
                    message=f"任务 '{task.name}' 已取消",
                    error=TaskCancelledError("任务已被取消"),
                )
                
                if done_callback:
                    try:
                        done_callback(task_result)
                    except Exception:
                        pass
                
                self._event_bus.publish_simple(
                    EventType.PROCESSING_CANCELLED,
                    {"task_id": task_id},
                )
                
                raise
                
            except Exception as e:
                task_info.status = TaskStatus.FAILED
                task_info.error = e
                
                task_result = TaskResult(
                    success=False,
                    message=f"任务 '{task.name}' 失败: {e}",
                    error=e,
                )
                
                if done_callback:
                    try:
                        done_callback(task_result)
                    except Exception:
                        pass
                
                self._event_bus.publish_simple(
                    EventType.PROCESSING_FAILED,
                    {"task_id": task_id, "error": str(e)},
                )
                
                raise
            finally:
                task_info.end_time = datetime.now()
        
        def task_wrapper():
            """另一个包装层，捕获所有异常"""
            try:
                return wrapped_task()
            except Exception:
                pass
        
        self._event_bus.publish_simple(
            EventType.PROCESSING_STARTED,
            {"task_id": task_id, "task_name": task.name},
        )
        
        with self._lock:
            future = self._executor.submit(task_wrapper)
            self._futures[task_id] = future
        
        return task_id
    
    def submit_function(
        self,
        func: Callable[..., T],
        name: str = "",
        args: tuple = (),
        kwargs: Dict = None,
        progress_callback: Callable[[ProgressInfo], None] = None,
        done_callback: Callable[[TaskResult], None] = None,
    ) -> str:
        """
        提交函数作为任务
        
        Args:
            func: 函数
            name: 任务名称
            args: 位置参数
            kwargs: 关键字参数
            progress_callback: 进度回调
            done_callback: 完成回调
            
        Returns:
            任务ID
        """
        task = FunctionTask(func, name, args, kwargs)
        return self.submit(task, progress_callback=progress_callback, done_callback=done_callback)
    
    def cancel(self, task_id: str, wait: bool = False, timeout: float = 5.0) -> bool:
        """
        取消任务
        
        Args:
            task_id: 任务ID
            wait: 是否等待任务结束
            timeout: 等待超时时间
            
        Returns:
            是否成功取消
        """
        with self._lock:
            if task_id not in self._tasks:
                return False
            
            task_info = self._tasks[task_id]
            
            if task_info.status in [TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED]:
                return False
            
            if task_info.cancellation_token:
                task_info.cancellation_token.cancel()
            
            if task_id in self._futures:
                future = self._futures[task_id]
                future.cancel()
                
                if wait:
                    try:
                        concurrent.futures.wait([future], timeout=timeout)
                    except Exception:
                        pass
            
            task_info.status = TaskStatus.CANCELLED
        
        self._event_bus.publish_simple(
            EventType.PROCESSING_CANCELLED,
            {"task_id": task_id},
        )
        
        return True
    
    def cancel_all(self) -> int:
        """
        取消所有运行中的任务
        
        Returns:
            取消的任务数量
        """
        cancelled_count = 0
        
        with self._lock:
            task_ids = list(self._tasks.keys())
        
        for task_id in task_ids:
            if self.cancel(task_id):
                cancelled_count += 1
        
        return cancelled_count
    
    def get_task_info(self, task_id: str) -> Optional[TaskInfo]:
        """
        获取任务信息
        
        Args:
            task_id: 任务ID
            
        Returns:
            任务信息
        """
        with self._lock:
            return self._tasks.get(task_id)
    
    def get_all_tasks(self) -> List[TaskInfo]:
        """
        获取所有任务信息
        
        Returns:
            任务信息列表
        """
        with self._lock:
            return list(self._tasks.values())
    
    def wait(self, task_id: str, timeout: float = None) -> Optional[Any]:
        """
        等待任务完成
        
        Args:
            task_id: 任务ID
            timeout: 超时时间
            
        Returns:
            任务结果
        """
        with self._lock:
            if task_id not in self._futures:
                return None
            
            future = self._futures[task_id]
        
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.CancelledError:
            return None
        except Exception:
            return None
    
    def shutdown(self, wait: bool = True) -> None:
        """
        关闭任务管理器
        
        Args:
            wait: 是否等待当前任务完成
        """
        if self._executor is not None:
            self._executor.shutdown(wait=wait)
            self._executor = None
        
        with self._lock:
            self._futures.clear()


def get_task_manager(max_workers: int = 4) -> TaskManager:
    """获取全局任务管理器实例"""
    return TaskManager(max_workers)
