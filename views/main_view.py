#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
主视图层 - 只负责UI显示，不包含业务逻辑
"""

import os
import sys
import threading
import tkinter as tk
from dataclasses import dataclass, field
from datetime import datetime
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageTk
import cv2

sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import GUI_CONFIG, OUTPUT_DIR
from core.interfaces import ProcessingOptions
from models.events import EventBus, EventType, get_event_bus


@dataclass
class ViewState:
    """视图状态"""
    current_image_path: Optional[str] = None
    current_image: Optional[np.ndarray] = None
    result_image: Optional[np.ndarray] = None
    is_processing: bool = False
    ocr_text: str = ""
    status_message: str = "就绪"
    progress: float = 0.0


class ImageCanvas:
    """图像显示画布"""
    
    def __init__(self, parent: tk.Widget, title: str = ""):
        self._title = title
        self._frame = ttk.LabelFrame(parent, text=title, padding="5")
        self._frame.pack(fill=tk.BOTH, expand=True)
        
        self._canvas = tk.Canvas(
            self._frame,
            bg='gray20',
            highlightthickness=1,
            highlightbackground='gray40',
        )
        self._canvas.pack(fill=tk.BOTH, expand=True)
        
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._current_image: Optional[np.ndarray] = None
        
        self._zoom_level: str = "fit"
        self._zoom_options = ["fit", "25%", "50%", "100%", "200%"]
    
    @property
    def frame(self) -> ttk.LabelFrame:
        return self._frame
    
    @property
    def canvas(self) -> tk.Canvas:
        return self._canvas
    
    def set_zoom(self, zoom: str) -> None:
        """设置缩放级别"""
        if zoom in self._zoom_options:
            self._zoom_level = zoom
            if self._current_image is not None:
                self.display_image(self._current_image)
    
    def display_image(self, image: np.ndarray) -> None:
        """
        显示图像
        
        Args:
            image: OpenCV格式的图像 (BGR)
        """
        if image is None:
            return
        
        self._current_image = image.copy()
        
        try:
            if len(image.shape) == 3:
                if image.shape[2] == 3:
                    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                elif image.shape[2] == 4:
                    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA))
                else:
                    pil_image = Image.fromarray(image)
            else:
                pil_image = Image.fromarray(image)
            
            display_image = self._apply_zoom(pil_image)
            
            self._photo = ImageTk.PhotoImage(display_image)
            
            self._canvas.delete("all")
            
            canvas_width = self._canvas.winfo_width()
            canvas_height = self._canvas.winfo_height()
            
            if canvas_width < 10:
                canvas_width = 400
            if canvas_height < 10:
                canvas_height = 300
            
            x = canvas_width // 2
            y = canvas_height // 2
            
            self._canvas.create_image(x, y, image=self._photo, anchor=tk.CENTER)
            
        except Exception as e:
            print(f"显示图像失败: {e}")
    
    def _apply_zoom(self, pil_image: Image.Image) -> Image.Image:
        """应用缩放"""
        if self._zoom_level == "fit":
            canvas_width = self._canvas.winfo_width()
            canvas_height = self._canvas.winfo_height()
            
            if canvas_width < 10:
                canvas_width = 400
            if canvas_height < 10:
                canvas_height = 300
            
            img_width, img_height = pil_image.size
            scale = min(canvas_width / img_width, canvas_height / img_height)
            scale = min(scale, 1.0)
            
            if scale != 1.0:
                new_width = int(img_width * scale)
                new_height = int(img_height * scale)
                return pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            return pil_image
        else:
            scale = float(self._zoom_level.strip('%')) / 100.0
            if scale != 1.0:
                img_width, img_height = pil_image.size
                new_width = int(img_width * scale)
                new_height = int(img_height * scale)
                return pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            return pil_image
    
    def clear(self) -> None:
        """清除画布"""
        self._canvas.delete("all")
        self._photo = None
        self._current_image = None


class MainView:
    """主视图类"""
    
    def __init__(self, root: tk.Tk):
        self._root = root
        self._state = ViewState()
        self._event_bus: EventBus = get_event_bus()
        
        self._controller: Optional[Any] = None
        
        self._setup_styles()
        self._create_ui()
        
        self._original_canvas: Optional[ImageCanvas] = None
        self._result_canvas: Optional[ImageCanvas] = None
        
        self._view_mode_var = tk.StringVar(value="split")
        self._zoom_var = tk.StringVar(value="fit")
    
    def _setup_styles(self) -> None:
        """设置样式"""
        style = ttk.Style()
        style.theme_use('clam')
        
        style.configure('Title.TLabel', font=('Microsoft YaHei UI', 16, 'bold'))
        style.configure('Heading.TLabel', font=('Microsoft YaHei UI', 11, 'bold'))
        style.configure('Custom.TButton', font=('Microsoft YaHei UI', 10))
        style.configure('Status.TLabel', font=('Microsoft YaHei UI', 9), foreground='gray')
        style.configure('Processing.TButton', font=('Microsoft YaHei UI', 10, 'bold'), foreground='red')
    
    def _create_ui(self) -> None:
        """创建UI"""
        main_frame = ttk.Frame(self._root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        self._create_title_bar(main_frame)
        self._create_content_area(main_frame)
        self._create_status_bar(main_frame)
    
    def _create_title_bar(self, parent: ttk.Frame) -> None:
        """创建标题栏"""
        title_frame = ttk.Frame(parent)
        title_frame.pack(fill=tk.X, pady=(0, 10))
        
        title_label = ttk.Label(
            title_frame,
            text="老旧证件照信息提取与智能修复系统",
            style='Title.TLabel'
        )
        title_label.pack()
        
        subtitle_label = ttk.Label(
            title_frame,
            text="OCR文字提取 | 图像修复 | 人脸增强 | 缺失补全",
            style='Status.TLabel'
        )
        subtitle_label.pack(pady=(5, 0))
    
    def _create_content_area(self, parent: ttk.Frame) -> None:
        """创建内容区域"""
        content_frame = ttk.Frame(parent)
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        self._create_left_panel(content_frame)
        self._create_right_panel(content_frame)
    
    def _create_left_panel(self, parent: ttk.Frame) -> None:
        """创建左侧面板"""
        left_panel = ttk.Frame(parent, width=300)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left_panel.pack_propagate(False)
        
        self._create_file_section(left_panel)
        self._create_options_section(left_panel)
        self._create_action_section(left_panel)
        self._create_info_section(left_panel)
        self._create_output_section(left_panel)
    
    def _create_file_section(self, parent: ttk.Frame) -> None:
        """创建文件操作区域"""
        file_frame = ttk.LabelFrame(parent, text="文件操作", padding="10")
        file_frame.pack(fill=tk.X, pady=(0, 10))
        
        self._open_btn = ttk.Button(
            file_frame,
            text="📂 打开图像",
            command=self._on_open_image,
            style='Custom.TButton'
        )
        self._open_btn.pack(fill=tk.X, pady=2)
        
        self._batch_btn = ttk.Button(
            file_frame,
            text="📁 批量处理",
            command=self._on_batch_process,
            style='Custom.TButton'
        )
        self._batch_btn.pack(fill=tk.X, pady=2)
        
        self._save_btn = ttk.Button(
            file_frame,
            text="📤 保存结果",
            command=self._on_save_result,
            style='Custom.TButton',
            state='disabled'
        )
        self._save_btn.pack(fill=tk.X, pady=2)
    
    def _create_options_section(self, parent: ttk.Frame) -> None:
        """创建选项区域"""
        options_frame = ttk.LabelFrame(parent, text="处理选项", padding="10")
        options_frame.pack(fill=tk.X, pady=(0, 10))
        
        self._ocr_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            options_frame,
            text="🔤 OCR文字提取",
            variable=self._ocr_var
        ).pack(anchor=tk.W, pady=2)
        
        self._restore_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            options_frame,
            text="🖼️ 图像画质修复",
            variable=self._restore_var
        ).pack(anchor=tk.W, pady=2)
        
        self._face_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            options_frame,
            text="👤 人脸增强",
            variable=self._face_var
        ).pack(anchor=tk.W, pady=2)
        
        self._inpaint_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            options_frame,
            text="🔧 缺失补全",
            variable=self._inpaint_var
        ).pack(anchor=tk.W, pady=2)
    
    def _create_action_section(self, parent: ttk.Frame) -> None:
        """创建操作区域"""
        action_frame = ttk.LabelFrame(parent, text="操作", padding="10")
        action_frame.pack(fill=tk.X, pady=(0, 10))
        
        self._process_btn = ttk.Button(
            action_frame,
            text="🚀 开始处理",
            command=self._on_start_processing,
            style='Custom.TButton',
            state='disabled'
        )
        self._process_btn.pack(fill=tk.X, pady=2)
        
        self._cancel_btn = ttk.Button(
            action_frame,
            text="⏹️ 取消处理",
            command=self._on_cancel_processing,
            style='Custom.TButton',
            state='disabled'
        )
        self._cancel_btn.pack(fill=tk.X, pady=2)
        
        ttk.Button(
            action_frame,
            text="🔄 重置",
            command=self._on_reset,
            style='Custom.TButton'
        ).pack(fill=tk.X, pady=2)
    
    def _create_info_section(self, parent: ttk.Frame) -> None:
        """创建信息区域"""
        info_frame = ttk.LabelFrame(parent, text="图像信息", padding="10")
        info_frame.pack(fill=tk.X, pady=(0, 10))
        
        self._info_text = scrolledtext.ScrolledText(
            info_frame,
            height=6,
            width=30,
            font=('Consolas', 9),
            state='disabled',
            wrap=tk.WORD
        )
        self._info_text.pack(fill=tk.X)
    
    def _create_output_section(self, parent: ttk.Frame) -> None:
        """创建输出区域"""
        output_frame = ttk.LabelFrame(parent, text="输出设置", padding="10")
        output_frame.pack(fill=tk.X)
        
        ttk.Button(
            output_frame,
            text="📂 打开输出目录",
            command=self._on_open_output_dir,
            style='Custom.TButton'
        ).pack(fill=tk.X, pady=2)
    
    def _create_right_panel(self, parent: ttk.Frame) -> None:
        """创建右侧面板"""
        right_panel = ttk.Frame(parent)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        notebook = ttk.Notebook(right_panel)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        viewer_frame = ttk.Frame(notebook, padding="5")
        notebook.add(viewer_frame, text="图像查看")
        
        self._create_image_viewer(viewer_frame)
        
        result_frame = ttk.Frame(notebook, padding="5")
        notebook.add(result_frame, text="处理结果")
        
        self._create_result_panel(result_frame)
        
        log_frame = ttk.Frame(notebook, padding="5")
        notebook.add(log_frame, text="日志")
        
        self._log_text = scrolledtext.ScrolledText(
            log_frame,
            font=('Consolas', 9),
            state='disabled',
            wrap=tk.WORD
        )
        self._log_text.pack(fill=tk.BOTH, expand=True)
    
    def _create_image_viewer(self, parent: ttk.Frame) -> None:
        """创建图像查看器"""
        toolbar = ttk.Frame(parent)
        toolbar.pack(fill=tk.X, pady=(0, 5))
        
        ttk.Radiobutton(
            toolbar,
            text="左右对比",
            variable=self._view_mode_var,
            value="split",
            command=self._on_view_mode_changed
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Radiobutton(
            toolbar,
            text="仅原图",
            variable=self._view_mode_var,
            value="original",
            command=self._on_view_mode_changed
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Radiobutton(
            toolbar,
            text="仅结果",
            variable=self._view_mode_var,
            value="result",
            command=self._on_view_mode_changed
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Label(toolbar, text="缩放:").pack(side=tk.LEFT, padx=(20, 5))
        
        zoom_combo = ttk.Combobox(
            toolbar,
            textvariable=self._zoom_var,
            values=["fit", "25%", "50%", "100%", "200%"],
            width=8,
            state='readonly'
        )
        zoom_combo.pack(side=tk.LEFT, padx=5)
        zoom_combo.bind('<<ComboboxSelected>>', self._on_zoom_changed)
        
        canvas_frame = ttk.Frame(parent)
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        self._original_canvas = ImageCanvas(canvas_frame, "原始图像")
        self._result_canvas = ImageCanvas(canvas_frame, "处理结果")
    
    def _create_result_panel(self, parent: ttk.Frame) -> None:
        """创建结果面板"""
        notebook = ttk.Notebook(parent)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        ocr_frame = ttk.Frame(notebook, padding="10")
        notebook.add(ocr_frame, text="OCR文字结果")
        
        self._ocr_result_text = scrolledtext.ScrolledText(
            ocr_frame,
            font=('Microsoft YaHei UI', 10),
            state='disabled',
            wrap=tk.WORD
        )
        self._ocr_result_text.pack(fill=tk.BOTH, expand=True)
        
        ttk.Button(
            ocr_frame,
            text="📋 复制文字",
            command=self._on_copy_ocr_text
        ).pack(pady=10)
        
        details_frame = ttk.Frame(notebook, padding="10")
        notebook.add(details_frame, text="处理详情")
        
        self._details_text = scrolledtext.ScrolledText(
            details_frame,
            font=('Consolas', 9),
            state='disabled',
            wrap=tk.WORD
        )
        self._details_text.pack(fill=tk.BOTH, expand=True)
    
    def _create_status_bar(self, parent: ttk.Frame) -> None:
        """创建状态栏"""
        status_frame = ttk.Frame(parent)
        status_frame.pack(fill=tk.X, pady=(10, 0))
        
        self._status_label = ttk.Label(
            status_frame,
            text="就绪 | 请选择一张图像开始处理",
            style='Status.TLabel'
        )
        self._status_label.pack(side=tk.LEFT)
        
        self._progress_var = tk.DoubleVar()
        self._progress_bar = ttk.Progressbar(
            status_frame,
            variable=self._progress_var,
            maximum=100,
            mode='determinate'
        )
        self._progress_bar.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(10, 0))
    
    def bind_controller(self, controller: Any) -> None:
        """绑定控制器"""
        self._controller = controller
    
    def show_image(self, image: np.ndarray, is_original: bool = True) -> None:
        """
        显示图像
        
        Args:
            image: OpenCV格式的图像
            is_original: 是否是原图
        """
        if is_original:
            self._state.current_image = image.copy()
            if self._original_canvas:
                self._original_canvas.display_image(image)
        else:
            self._state.result_image = image.copy()
            if self._result_canvas:
                self._result_canvas.display_image(image)
    
    def update_progress(self, progress: float, message: str = "") -> None:
        """
        更新进度
        
        Args:
            progress: 进度 (0-1)
            message: 进度消息
        """
        self._state.progress = progress
        self._state.status_message = message
        
        self._progress_var.set(progress * 100)
        
        if message:
            self._status_label.config(text=message)
        
        self.log_message(f"[进度] {message} ({progress*100:.1f}%)")
    
    def show_ocr_result(self, text: str) -> None:
        """
        显示OCR结果
        
        Args:
            text: OCR文本
        """
        self._state.ocr_text = text
        
        self._ocr_result_text.config(state='normal')
        self._ocr_result_text.delete(1.0, tk.END)
        self._ocr_result_text.insert(tk.END, text if text else "未提取到文字")
        self._ocr_result_text.config(state='disabled')
    
    def show_details(self, details: str) -> None:
        """
        显示处理详情
        
        Args:
            details: 详情文本
        """
        self._details_text.config(state='normal')
        self._details_text.delete(1.0, tk.END)
        self._details_text.insert(tk.END, details)
        self._details_text.config(state='disabled')
    
    def show_message(self, message: str, message_type: str = "info") -> None:
        """
        显示消息
        
        Args:
            message: 消息文本
            message_type: 消息类型 ('info', 'warning', 'error')
        """
        self.log_message(f"[{message_type.upper()}] {message}")
        
        if message_type == "info":
            messagebox.showinfo("信息", message)
        elif message_type == "warning":
            messagebox.showwarning("警告", message)
        elif message_type == "error":
            messagebox.showerror("错误", message)
    
    def set_processing_state(self, is_processing: bool) -> None:
        """
        设置处理状态
        
        Args:
            is_processing: 是否正在处理
        """
        self._state.is_processing = is_processing
        
        if is_processing:
            self._process_btn.config(state='disabled')
            self._cancel_btn.config(state='normal')
            self._open_btn.config(state='disabled')
            self._save_btn.config(state='disabled')
        else:
            self._process_btn.config(state='normal' if self._state.current_image else 'disabled')
            self._cancel_btn.config(state='disabled')
            self._open_btn.config(state='normal')
            self._save_btn.config(state='normal' if self._state.result_image is not None else 'disabled')
    
    def update_image_info(self, info: Dict[str, Any]) -> None:
        """
        更新图像信息
        
        Args:
            info: 图像信息字典
        """
        info_text = ""
        if "path" in info:
            info_text += f"文件: {os.path.basename(info['path'])}\n"
        if "width" in info and "height" in info:
            info_text += f"尺寸: {info['width']} x {info['height']}\n"
        if "file_size" in info:
            size_mb = info['file_size'] / 1024 / 1024
            info_text += f"大小: {size_mb:.2f} MB\n"
        
        self._info_text.config(state='normal')
        self._info_text.delete(1.0, tk.END)
        self._info_text.insert(tk.END, info_text if info_text else "无信息")
        self._info_text.config(state='disabled')
    
    def log_message(self, message: str) -> None:
        """
        记录日志消息
        
        Args:
            message: 日志消息
        """
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_message = f"[{timestamp}] {message}\n"
        
        self._log_text.config(state='normal')
        self._log_text.insert(tk.END, log_message)
        self._log_text.see(tk.END)
        self._log_text.config(state='disabled')
    
    def get_processing_options(self) -> ProcessingOptions:
        """
        获取处理选项
        
        Returns:
            处理选项
        """
        return ProcessingOptions(
            extract_text=self._ocr_var.get(),
            restore_image=self._restore_var.get(),
            enhance_face=self._face_var.get(),
            inpaint=self._inpaint_var.get(),
        )
    
    def _on_open_image(self) -> None:
        """打开图像按钮回调"""
        file_path = filedialog.askopenfilename(
            title="选择图像文件",
            filetypes=[
                ("图像文件", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_path and self._controller:
            result = self._controller.load_image(file_path)
            if result.success:
                self._state.current_image_path = file_path
                self._process_btn.config(state='normal')
                
                if result.data:
                    self.update_image_info(result.data)
                
                self.log_message(f"已加载图像: {os.path.basename(file_path)}")
            else:
                self.show_message(f"加载图像失败: {result.message}", "error")
    
    def _on_start_processing(self) -> None:
        """开始处理按钮回调"""
        if self._controller:
            if self._controller.start_processing():
                self.set_processing_state(True)
                self.log_message("开始处理...")
            else:
                self.show_message("无法启动处理", "warning")
    
    def _on_cancel_processing(self) -> None:
        """取消处理按钮回调"""
        if self._controller:
            if self._controller.cancel_processing():
                self.log_message("正在取消处理...")
            else:
                self.show_message("没有正在运行的处理任务", "warning")
    
    def _on_reset(self) -> None:
        """重置按钮回调"""
        self._state = ViewState()
        
        if self._original_canvas:
            self._original_canvas.clear()
        if self._result_canvas:
            self._result_canvas.clear()
        
        for widget in [self._info_text, self._ocr_result_text, self._details_text]:
            widget.config(state='normal')
            widget.delete(1.0, tk.END)
            widget.config(state='disabled')
        
        self._process_btn.config(state='disabled')
        self._cancel_btn.config(state='disabled')
        self._save_btn.config(state='disabled')
        
        self._progress_var.set(0)
        self._status_label.config(text="就绪 | 请选择一张图像开始处理")
        
        if self._controller:
            self._controller.reset()
        
        self.log_message("已重置")
    
    def _on_save_result(self) -> None:
        """保存结果按钮回调"""
        if self._state.result_image is None:
            self.show_message("没有可保存的结果", "warning")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="保存结果",
            defaultextension=".png",
            filetypes=[
                ("PNG图像", "*.png"),
                ("JPEG图像", "*.jpg *.jpeg"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_path:
            try:
                from utils import save_image
                save_image(self._state.result_image, file_path)
                self.log_message(f"结果已保存到: {file_path}")
                self.show_message("保存成功!", "info")
            except Exception as e:
                self.show_message(f"保存失败: {e}", "error")
    
    def _on_batch_process(self) -> None:
        """批量处理按钮回调"""
        self.show_message(
            "批量处理功能请使用命令行模式:\n\n"
            "python main.py -i <输入目录> -o <输出目录> -b\n\n"
            "或查看帮助: python main.py -h",
            "info"
        )
    
    def _on_open_output_dir(self) -> None:
        """打开输出目录按钮回调"""
        try:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            os.startfile(str(OUTPUT_DIR))
            self.log_message(f"已打开输出目录: {OUTPUT_DIR}")
        except Exception as e:
            self.show_message(f"无法打开目录: {e}", "error")
    
    def _on_copy_ocr_text(self) -> None:
        """复制OCR文字按钮回调"""
        if self._state.ocr_text:
            try:
                self._root.clipboard_clear()
                self._root.clipboard_append(self._state.ocr_text)
                self.log_message("OCR文字已复制到剪贴板")
                self.show_message("文字已复制到剪贴板!", "info")
            except Exception as e:
                self.show_message(f"复制失败: {e}", "error")
        else:
            self.show_message("没有可复制的文字", "warning")
    
    def _on_view_mode_changed(self) -> None:
        """视图模式改变回调"""
        mode = self._view_mode_var.get()
        
        if not self._original_canvas or not self._result_canvas:
            return
        
        if mode == "split":
            self._original_canvas.frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            self._result_canvas.frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        elif mode == "original":
            self._result_canvas.frame.pack_forget()
            self._original_canvas.frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        elif mode == "result":
            self._original_canvas.frame.pack_forget()
            self._result_canvas.frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
    
    def _on_zoom_changed(self, event: Any = None) -> None:
        """缩放改变回调"""
        zoom = self._zoom_var.get()
        
        if self._original_canvas:
            self._original_canvas.set_zoom(zoom)
        if self._result_canvas:
            self._result_canvas.set_zoom(zoom)
