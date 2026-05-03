#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
服务层
"""

from .task_manager import (
    BaseTask,
    FunctionTask,
    ITask,
    TaskInfo,
    TaskManager,
    TaskPriority,
    get_task_manager,
)
from .module_wrappers import (
    BaseModuleWrapper,
    FallbackStrategy,
    FaceEnhancementWrapper,
    InpaintingModuleWrapper,
    ModuleResult,
    ModuleStatus,
    OCRModuleWrapper,
    RestorationModuleWrapper,
)
from .processing_service import ProcessingService

__all__ = [
    "BaseTask",
    "FunctionTask",
    "ITask",
    "TaskInfo",
    "TaskManager",
    "TaskPriority",
    "get_task_manager",
    "BaseModuleWrapper",
    "FallbackStrategy",
    "FaceEnhancementWrapper",
    "InpaintingModuleWrapper",
    "ModuleResult",
    "ModuleStatus",
    "OCRModuleWrapper",
    "RestorationModuleWrapper",
    "ProcessingService",
]
