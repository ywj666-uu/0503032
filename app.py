#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
老旧证件照信息提取与智能修复系统
新版主程序入口 - 基于分层架构
"""

import argparse
import os
import sys
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import OUTPUT_DIR
from core.interfaces import (
    CancellationToken,
    ProcessingOptions,
    ProcessingResult,
    TaskResult,
)
from controllers import MainController, get_main_controller
from models.events import EventBus, EventType, get_event_bus
from services import ProcessingService, TaskManager, get_task_manager
from views import MainView


class Application:
    """应用程序主类"""
    
    _instance: Optional['Application'] = None
    
    def __new__(cls) -> 'Application':
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self._root: Optional[tk.Tk] = None
        self._view: Optional[MainView] = None
        self._controller: Optional[MainController] = None
        self._event_bus: EventBus = get_event_bus()
        self._task_manager: TaskManager = get_task_manager()
        
        self._initialized = True
    
    def run_gui(self) -> None:
        """运行GUI模式"""
        self._root = tk.Tk()
        self._root.title("老旧证件照信息提取与智能修复系统")
        self._root.geometry("1200x800")
        self._root.minsize(1000, 700)
        
        self._view = MainView(self._root)
        
        self._controller = get_main_controller()
        self._controller.bind_view(self._view)
        self._view.bind_controller(self._controller)
        
        self._setup_event_listeners()
        
        self._view.log_message("系统正在初始化...")
        self._controller.initialize_async(callback=self._on_initialization_complete)
        
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)
        
        self._root.mainloop()
    
    def _setup_event_listeners(self) -> None:
        """设置事件监听器"""
        self._event_bus.subscribe(
            EventType.PROCESSING_COMPLETED,
            self._on_processing_completed,
        )
        
        self._event_bus.subscribe(
            EventType.PROCESSING_FAILED,
            self._on_processing_failed,
        )
        
        self._event_bus.subscribe(
            EventType.IMAGE_LOADED,
            self._on_image_loaded,
        )
        
        self._event_bus.subscribe(
            EventType.ERROR_OCCURRED,
            self._on_error_occurred,
        )
        
        self._event_bus.subscribe(
            EventType.WARNING_ISSUED,
            self._on_warning_issued,
        )
        
        self._event_bus.subscribe(
            EventType.INFO_MESSAGE,
            self._on_info_message,
        )
    
    def _on_initialization_complete(self, result: TaskResult) -> None:
        """初始化完成回调"""
        if self._view is None:
            return
        
        if result.success:
            self._view.log_message("系统初始化完成!")
            self._view.log_message(result.message)
            self._view.update_progress(1.0, "系统就绪 | 请选择一张图像开始处理")
        else:
            self._view.log_message(f"系统初始化警告: {result.message}")
            self._view.log_message("部分功能可能受限，将使用降级方案")
    
    def _on_processing_completed(self, event) -> None:
        """处理完成事件"""
        if self._view is None or self._controller is None:
            return
        
        result = self._controller.get_last_result()
        
        if result and result.success:
            if result.ocr_result:
                self._view.show_ocr_result(result.ocr_result.text)
            
            details = self._format_result_details(result)
            self._view.show_details(details)
            
            if result.output_paths and "final" in result.output_paths:
                try:
                    from utils import load_image
                    final_image = load_image(result.output_paths["final"], mode="bgr")
                    self._view.show_image(final_image, is_original=False)
                except Exception as e:
                    self._view.log_message(f"无法加载结果图像: {e}")
    
    def _on_processing_failed(self, event) -> None:
        """处理失败事件"""
        if self._view is None:
            return
        
        data = event.data or {}
        error = data.get("error", "未知错误")
        
        self._view.log_message(f"处理失败: {error}")
        
        if "traceback" in data:
            self._view.log_message(f"详细错误: {data['traceback']}")
    
    def _on_image_loaded(self, event) -> None:
        """图像加载事件"""
        if self._view is None:
            return
        
        data = event.data or {}
        
        if "image" in data and data["image"] is not None:
            self._view.show_image(data["image"], is_original=True)
        
        self._view.update_image_info(data)
    
    def _on_error_occurred(self, event) -> None:
        """错误事件"""
        if self._view is None:
            return
        
        data = event.data or {}
        error = data.get("error", "未知错误")
        
        self._view.log_message(f"[错误] {error}")
    
    def _on_warning_issued(self, event) -> None:
        """警告事件"""
        if self._view is None:
            return
        
        data = event.data or {}
        message = data if isinstance(data, str) else data.get("message", str(data))
        
        self._view.log_message(f"[警告] {message}")
    
    def _on_info_message(self, event) -> None:
        """信息事件"""
        if self._view is None:
            return
        
        data = event.data or {}
        message = data if isinstance(data, str) else data.get("message", str(data))
        
        self._view.log_message(f"[信息] {message}")
    
    def _format_result_details(self, result: ProcessingResult) -> str:
        """格式化结果详情"""
        details = "=" * 60 + "\n"
        details += "处理详情\n"
        details += "=" * 60 + "\n\n"
        
        details += f"输入文件: {result.original_path}\n"
        details += f"输出目录: {result.output_dir}\n\n"
        
        if result.start_time and result.end_time:
            duration = result.duration
            details += f"处理时间: {duration:.2f} 秒\n\n"
        
        details += "处理步骤:\n"
        details += "-" * 40 + "\n"
        
        steps = result.steps_completed
        step_names = {
            "inpainting": "缺失补全",
            "restoration": "图像修复",
            "face_enhancement": "人脸增强",
            "ocr": "文字提取",
        }
        
        for step_name, completed in steps.items():
            status = "✓ 完成" if completed else "✗ 跳过/失败"
            display_name = step_names.get(step_name, step_name)
            details += f"  {display_name}: {status}\n"
        
        if result.face_regions:
            details += f"\n检测到人脸: {len(result.face_regions)} 张\n"
        
        if result.warnings:
            details += "\n警告信息:\n"
            details += "-" * 40 + "\n"
            for warning in result.warnings:
                details += f"  ⚠ {warning}\n"
        
        if result.output_paths:
            details += "\n输出文件:\n"
            details += "-" * 40 + "\n"
            for name, path in result.output_paths.items():
                details += f"  {name}: {path}\n"
        
        details += "\n" + "=" * 60 + "\n"
        details += f"处理结果: {'成功' if result.success else '失败'}\n"
        
        if not result.success and result.error_message:
            details += f"错误信息: {result.error_message}\n"
        
        return details
    
    def _on_close(self) -> None:
        """关闭事件"""
        if self._root is None:
            return
        
        from tkinter import messagebox
        
        if self._controller and self._controller.is_processing():
            if messagebox.askyesno("确认退出", "有正在处理的任务，确定要退出吗？\n\n正在进行的任务将被取消。"):
                if self._controller:
                    self._controller.cancel_processing()
                
                self._shutdown()
                self._root.destroy()
        else:
            self._shutdown()
            self._root.destroy()
    
    def _shutdown(self) -> None:
        """关闭应用程序"""
        if self._controller:
            self._controller.dispose()
        
        if self._task_manager:
            self._task_manager.shutdown(wait=False)


def run_cli(args) -> None:
    """运行命令行模式"""
    print("=" * 60)
    print("老旧证件照信息提取与智能修复系统")
    print("=" * 60)
    print()
    
    processing_service = ProcessingService()
    
    print("正在初始化系统...")
    init_result = processing_service.initialize()
    
    if not init_result.success:
        print(f"警告: {init_result.message}")
        print("部分功能可能受限")
    else:
        print("系统初始化完成!")
        if init_result.data:
            print(f"就绪模块: {init_result.data.get('ready_count', 0)}/{init_result.data.get('total_count', 0)}")
    
    print()
    
    options = ProcessingOptions(
        extract_text=not args.no_ocr,
        restore_image=not args.no_restore,
        enhance_face=not args.no_face,
        inpaint=not args.no_inpaint,
    )
    
    cancellation_token = CancellationToken()
    
    def signal_handler(signum, frame):
        print("\n收到取消信号，正在停止处理...")
        cancellation_token.cancel()
    
    try:
        import signal
        signal.signal(signal.SIGINT, signal_handler)
    except (ImportError, AttributeError):
        pass
    
    if args.batch:
        run_batch_processing(
            processing_service,
            args.input,
            args.output,
            options,
            args.recursive,
            cancellation_token,
        )
    else:
        run_single_processing(
            processing_service,
            args.input,
            args.output,
            options,
            cancellation_token,
        )


def run_single_processing(
    service: ProcessingService,
    input_path: str,
    output_dir: Optional[str],
    options: ProcessingOptions,
    cancellation_token: CancellationToken,
) -> None:
    """运行单张图像处理"""
    if not os.path.exists(input_path):
        print(f"错误: 文件不存在: {input_path}")
        sys.exit(1)
    
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(str(OUTPUT_DIR), f"single_{timestamp}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"输入文件: {input_path}")
    print(f"输出目录: {output_dir}")
    print()
    print("处理选项:")
    print(f"  OCR文字提取: {'启用' if options.extract_text else '禁用'}")
    print(f"  图像修复: {'启用' if options.restore_image else '禁用'}")
    print(f"  人脸增强: {'启用' if options.enhance_face else '禁用'}")
    print(f"  缺失补全: {'启用' if options.inpaint else '禁用'}")
    print()
    print("开始处理...")
    print("-" * 60)
    
    class ProgressCallback:
        def on_progress(self, info):
            step_name = info.step.value if info.step else "处理中"
            print(f"[{info.progress*100:.0f}%] {step_name}: {info.message}")
    
    try:
        result = service.process_image(
            image_path=input_path,
            output_dir=output_dir,
            options=options,
            progress_callback=ProgressCallback(),
            cancellation_token=cancellation_token,
        )
        
        print()
        print("-" * 60)
        
        if result.success:
            print("✅ 处理成功!")
            print(f"\n输出目录: {output_dir}")
            
            if result.ocr_result and result.ocr_result.text.strip():
                print(f"\n提取的文字 ({result.ocr_result.engine}):")
                print("-" * 40)
                print(result.ocr_result.text[:500])
                if len(result.ocr_result.text) > 500:
                    print(f"... (共 {len(result.ocr_result.text)} 字符)")
                print("-" * 40)
            
            if result.duration:
                print(f"\n处理耗时: {result.duration:.2f} 秒")
        else:
            print("❌ 处理失败!")
            if result.error_message:
                print(f"错误: {result.error_message}")
            
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n\n处理已被用户取消")
        sys.exit(0)


def run_batch_processing(
    service: ProcessingService,
    input_dir: str,
    output_dir: Optional[str],
    options: ProcessingOptions,
    recursive: bool,
    cancellation_token: CancellationToken,
) -> None:
    """运行批量处理"""
    if not os.path.isdir(input_dir):
        print(f"错误: 不是目录: {input_dir}")
        sys.exit(1)
    
    from utils import list_images_in_directory
    
    image_files = list_images_in_directory(input_dir, recursive=recursive)
    
    if not image_files:
        print(f"在目录中未找到图像文件: {input_dir}")
        sys.exit(0)
    
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(str(OUTPUT_DIR), f"batch_{timestamp}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    print(f"找到图像: {len(image_files)} 个")
    print()
    
    success_count = 0
    failed_count = 0
    cancelled_count = 0
    
    for i, image_path in enumerate(image_files, 1):
        if cancellation_token.is_cancelled():
            print("\n处理已取消")
            cancelled_count = len(image_files) - i + 1
            break
        
        print(f"\n[{i}/{len(image_files)}] 处理: {os.path.basename(image_path)}")
        print("-" * 60)
        
        rel_path = os.path.relpath(image_path, input_dir)
        file_output_dir = os.path.join(output_dir, os.path.dirname(rel_path))
        
        try:
            result = service.process_image(
                image_path=image_path,
                output_dir=file_output_dir,
                options=options,
                cancellation_token=cancellation_token,
            )
            
            if result.success:
                success_count += 1
                print(f"✅ 成功")
            else:
                failed_count += 1
                print(f"❌ 失败: {result.error_message}")
                
        except Exception as e:
            failed_count += 1
            print(f"❌ 错误: {e}")
    
    print()
    print("=" * 60)
    print("批量处理完成!")
    print(f"  总数: {len(image_files)}")
    print(f"  成功: {success_count}")
    print(f"  失败: {failed_count}")
    print(f"  取消: {cancelled_count}")
    print(f"  输出目录: {output_dir}")
    print("=" * 60)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="老旧证件照信息提取与智能修复系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 启动GUI界面
  python app.py
  
  # 处理单张图像
  python app.py -i "证件照.jpg" -o "output/"
  
  # 批量处理目录
  python app.py -i "输入目录/" -o "输出目录/" -b
  
  # 禁用某些功能
  python app.py -i "image.jpg" --no-ocr --no-inpaint
        """
    )
    
    parser.add_argument(
        "--input", "-i",
        type=str,
        help="输入图像路径或目录 (命令行模式必需)",
        default=None,
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="输出目录",
        default=None,
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="不执行OCR文字提取",
    )
    parser.add_argument(
        "--no-restore",
        action="store_true",
        help="不执行图像修复",
    )
    parser.add_argument(
        "--no-face",
        action="store_true",
        help="不执行人脸增强",
    )
    parser.add_argument(
        "--no-inpaint",
        action="store_true",
        help="不执行缺失补全",
    )
    parser.add_argument(
        "--batch", "-b",
        action="store_true",
        help="批量处理目录",
    )
    parser.add_argument(
        "--recursive", "-r",
        action="store_true",
        help="递归处理子目录 (仅批量模式)",
    )
    parser.add_argument(
        "--gui", "-g",
        action="store_true",
        help="强制启动GUI界面",
    )
    
    args = parser.parse_args()
    
    if args.gui or args.input is None:
        app = Application()
        app.run_gui()
    else:
        run_cli(args)


if __name__ == "__main__":
    main()
