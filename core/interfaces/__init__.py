#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
核心接口模块
"""

from .base import (
    TaskStatus,
    ProcessingStep,
    ProgressInfo,
    TaskResult,
    ProcessingOptions,
    ImageInfo,
    OCRResult,
    FaceRegion,
    ProcessingResult,
    CancellationToken,
    TaskCancelledError,
    ModuleInitializationError,
    ProcessingError,
    IProgressCallback,
    IProcessingService,
    IViewController,
    IMainView,
)

__all__ = [
    "TaskStatus",
    "ProcessingStep",
    "ProgressInfo",
    "TaskResult",
    "ProcessingOptions",
    "ImageInfo",
    "OCRResult",
    "FaceRegion",
    "ProcessingResult",
    "CancellationToken",
    "TaskCancelledError",
    "ModuleInitializationError",
    "ProcessingError",
    "IProgressCallback",
    "IProcessingService",
    "IViewController",
    "IMainView",
]
