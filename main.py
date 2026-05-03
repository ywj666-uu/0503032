#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
老旧证件照信息提取与智能修复系统
主程序入口
"""

import os
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict

import numpy as np
from PIL import Image, ImageTk
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import OUTPUT_DIR, GUI_CONFIG
from core import PhotoRestorationSystem
from utils import load_image, cv2_to_pil


class PhotoRestorationApp:
    """GUI应用程序"""
    
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(GUI_CONFIG.get("title", "老旧证件照信息提取与智能修复系统"))
        self.root.geometry(f"{GUI_CONFIG.get('width', 1200)}x{GUI_CONFIG.get('height', 800)}")
        self.root.minsize(1000, 700)
        
        self.system = None
        self.current_image_path = None
        self.current_image = None
        self.result_image = None
        self.processing = False
        
        self.setup_ui()
        self.initialize_system_async()
    
    def setup_ui(self):
        """设置UI界面"""
        style = ttk.Style()
        style.theme_use('clam')
        
        style.configure('Title.TLabel', font=('Microsoft YaHei UI', 16, 'bold'))
        style.configure('Heading.TLabel', font=('Microsoft YaHei UI', 11, 'bold'))
        style.configure('Custom.TButton', font=('Microsoft YaHei UI', 10))
        style.configure('Status.TLabel', font=('Microsoft YaHei UI', 9), foreground='gray')
        
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        top_frame = ttk.Frame(main_frame)
        top_frame.pack(fill=tk.X, pady=(0, 10))
        
        title_label = ttk.Label(
            top_frame,
            text="老旧证件照信息提取与智能修复系统",
            style='Title.TLabel'
        )
        title_label.pack()
        
        subtitle_label = ttk.Label(
            top_frame,
            text="OCR文字提取 | 图像修复 | 人脸增强 | 缺失补全",
            style='Status.TLabel'
        )
        subtitle_label.pack(pady=(5, 0))
        
        content_frame = ttk.Frame(main_frame)
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        left_panel = ttk.Frame(content_frame, width=300)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left_panel.pack_propagate(False)
        
        self.setup_left_panel(left_panel)
        
        right_panel = ttk.Frame(content_frame)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.setup_right_panel(right_panel)
        
        bottom_frame = ttk.Frame(main_frame)
        bottom_frame.pack(fill=tk.X, pady=(10, 0))
        
        self.status_label = ttk.Label(
            bottom_frame,
            text="就绪 | 请选择一张图像开始处理",
            style='Status.TLabel'
        )
        self.status_label.pack(side=tk.LEFT)
        
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(
            bottom_frame,
            variable=self.progress_var,
            maximum=100,
            mode='determinate'
        )
        self.progress_bar.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(10, 0))
    
    def setup_left_panel(self, parent):
        """设置左侧面板"""
        file_frame = ttk.LabelFrame(parent, text="文件操作", padding="10")
        file_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(
            file_frame,
            text="📂 打开图像",
            command=self.open_image,
            style='Custom.TButton'
        ).pack(fill=tk.X, pady=2)
        
        ttk.Button(
            file_frame,
            text="📁 批量处理",
            command=self.open_batch_dialog,
            style='Custom.TButton'
        ).pack(fill=tk.X, pady=2)
        
        ttk.Button(
            file_frame,
            text="📤 保存结果",
            command=self.save_result,
            style='Custom.TButton',
            state='disabled'
        ).pack(fill=tk.X, pady=2)
        
        options_frame = ttk.LabelFrame(parent, text="处理选项", padding="10")
        options_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.ocr_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            options_frame,
            text="🔤 OCR文字提取",
            variable=self.ocr_var
        ).pack(anchor=tk.W, pady=2)
        
        self.restore_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            options_frame,
            text="🖼️ 图像画质修复",
            variable=self.restore_var
        ).pack(anchor=tk.W, pady=2)
        
        self.face_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            options_frame,
            text="👤 人脸增强",
            variable=self.face_var
        ).pack(anchor=tk.W, pady=2)
        
        self.inpaint_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            options_frame,
            text="🔧 缺失补全",
            variable=self.inpaint_var
        ).pack(anchor=tk.W, pady=2)
        
        action_frame = ttk.LabelFrame(parent, text="操作", padding="10")
        action_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.process_btn = ttk.Button(
            action_frame,
            text="🚀 开始处理",
            command=self.start_processing,
            style='Custom.TButton',
            state='disabled'
        )
        self.process_btn.pack(fill=tk.X, pady=2)
        
        ttk.Button(
            action_frame,
            text="🔄 重置",
            command=self.reset,
            style='Custom.TButton'
        ).pack(fill=tk.X, pady=2)
        
        info_frame = ttk.LabelFrame(parent, text="图像信息", padding="10")
        info_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.info_text = scrolledtext.ScrolledText(
            info_frame,
            height=8,
            width=30,
            font=('Consolas', 9),
            state='disabled'
        )
        self.info_text.pack(fill=tk.X)
        
        output_frame = ttk.LabelFrame(parent, text="输出设置", padding="10")
        output_frame.pack(fill=tk.X)
        
        ttk.Button(
            output_frame,
            text="📂 打开输出目录",
            command=self.open_output_dir,
            style='Custom.TButton'
        ).pack(fill=tk.X, pady=2)
    
    def setup_right_panel(self, parent):
        """设置右侧面板"""
        notebook = ttk.Notebook(parent)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        viewer_frame = ttk.Frame(notebook, padding="5")
        notebook.add(viewer_frame, text="图像查看")
        
        self.setup_image_viewer(viewer_frame)
        
        result_frame = ttk.Frame(notebook, padding="5")
        notebook.add(result_frame, text="处理结果")
        
        self.setup_result_panel(result_frame)
        
        log_frame = ttk.Frame(notebook, padding="5")
        notebook.add(log_frame, text="日志")
        
        self.log_text = scrolledtext.ScrolledText(
            log_frame,
            font=('Consolas', 9),
            state='disabled'
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)
    
    def setup_image_viewer(self, parent):
        """设置图像查看器"""
        toolbar = ttk.Frame(parent)
        toolbar.pack(fill=tk.X, pady=(0, 5))
        
        self.view_mode_var = tk.StringVar(value="split")
        ttk.Radiobutton(
            toolbar,
            text="左右对比",
            variable=self.view_mode_var,
            value="split",
            command=self.update_view
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Radiobutton(
            toolbar,
            text="仅原图",
            variable=self.view_mode_var,
            value="original",
            command=self.update_view
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Radiobutton(
            toolbar,
            text="仅结果",
            variable=self.view_mode_var,
            value="result",
            command=self.update_view
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Label(toolbar, text="缩放:").pack(side=tk.LEFT, padx=(20, 5))
        
        self.zoom_var = tk.StringVar(value="fit")
        ttk.Combobox(
            toolbar,
            textvariable=self.zoom_var,
            values=["fit", "25%", "50%", "100%", "200%"],
            width=8,
            state='readonly'
        ).pack(side=tk.LEFT, padx=5)
        self.zoom_var.trace('w', lambda *args: self.update_view())
        
        canvas_frame = ttk.Frame(parent)
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        self.original_canvas = tk.Canvas(
            canvas_frame,
            bg='gray20',
            highlightthickness=1,
            highlightbackground='gray40'
        )
        self.original_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        self.original_label = ttk.Label(canvas_frame, text="原始图像")
        self.original_label.pack(side=tk.LEFT, before=self.original_canvas)
        
        self.result_canvas = tk.Canvas(
            canvas_frame,
            bg='gray20',
            highlightthickness=1,
            highlightbackground='gray40'
        )
        self.result_canvas.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.result_label = ttk.Label(canvas_frame, text="处理结果")
        self.result_label.pack(side=tk.RIGHT, before=self.result_canvas)
        
        self.original_photo = None
        self.result_photo = None
    
    def setup_result_panel(self, parent):
        """设置结果面板"""
        notebook = ttk.Notebook(parent)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        ocr_frame = ttk.Frame(notebook, padding="10")
        notebook.add(ocr_frame, text="OCR文字结果")
        
        self.ocr_text = scrolledtext.ScrolledText(
            ocr_frame,
            font=('Microsoft YaHei UI', 10),
            state='disabled'
        )
        self.ocr_text.pack(fill=tk.BOTH, expand=True)
        
        ttk.Button(
            ocr_frame,
            text="📋 复制文字",
            command=self.copy_ocr_text
        ).pack(pady=10)
        
        details_frame = ttk.Frame(notebook, padding="10")
        notebook.add(details_frame, text="处理详情")
        
        self.details_text = scrolledtext.ScrolledText(
            details_frame,
            font=('Consolas', 9),
            state='disabled'
        )
        self.details_text.pack(fill=tk.BOTH, expand=True)
    
    def initialize_system_async(self):
        """异步初始化系统"""
        self.update_status("正在初始化系统，请稍候...")
        
        def init():
            try:
                self.system = PhotoRestorationSystem()
                self.system.initialize()
                self.root.after(0, lambda: self.update_status("系统初始化完成 | 请选择一张图像开始处理"))
            except Exception as e:
                self.root.after(0, lambda: self.update_status(f"系统初始化警告: {e}"))
        
        thread = threading.Thread(target=init, daemon=True)
        thread.start()
    
    def open_image(self):
        """打开图像文件"""
        file_path = filedialog.askopenfilename(
            title="选择图像文件",
            filetypes=[
                ("图像文件", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"),
                ("JPEG图像", "*.jpg *.jpeg"),
                ("PNG图像", "*.png"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_path:
            self.load_image(file_path)
    
    def load_image(self, file_path: str):
        """加载图像"""
        try:
            self.current_image_path = file_path
            self.current_image = load_image(file_path, mode="bgr")
            
            self.display_image(self.current_image, "original")
            
            from utils import get_image_info
            info = get_image_info(file_path)
            
            info_text = f"文件: {os.path.basename(file_path)}\n"
            info_text += f"路径: {file_path}\n"
            info_text += f"尺寸: {info.get('width', '?')} x {info.get('height', '?')}\n"
            if 'channels' in info:
                info_text += f"通道: {info['channels']}\n"
            if 'file_size' in info:
                size_mb = info['file_size'] / 1024 / 1024
                info_text += f"大小: {size_mb:.2f} MB\n"
            
            self.info_text.config(state='normal')
            self.info_text.delete(1.0, tk.END)
            self.info_text.insert(tk.END, info_text)
            self.info_text.config(state='disabled')
            
            self.process_btn.config(state='normal')
            self.update_status(f"已加载: {os.path.basename(file_path)}")
            self.log(f"已加载图像: {file_path}")
            
        except Exception as e:
            messagebox.showerror("错误", f"无法加载图像: {e}")
            self.log(f"加载图像失败: {e}")
    
    def display_image(self, image: np.ndarray, canvas_type: str = "original"):
        """在画布上显示图像"""
        try:
            if image is None:
                return
            
            if len(image.shape) == 3:
                if image.shape[2] == 3:
                    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                elif image.shape[2] == 4:
                    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA))
                else:
                    pil_image = Image.fromarray(image)
            else:
                pil_image = Image.fromarray(image)
            
            canvas = self.original_canvas if canvas_type == "original" else self.result_canvas
            canvas.update()
            
            canvas_width = canvas.winfo_width()
            canvas_height = canvas.winfo_height()
            
            if canvas_width < 10 or canvas_height < 10:
                canvas_width = 400
                canvas_height = 300
            
            zoom = self.zoom_var.get()
            if zoom == "fit":
                img_width, img_height = pil_image.size
                scale = min(canvas_width / img_width, canvas_height / img_height)
                scale = min(scale, 1.0)
            else:
                scale = float(zoom.strip('%')) / 100.0
            
            if scale != 1.0:
                new_width = int(pil_image.width * scale)
                new_height = int(pil_image.height * scale)
                pil_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            photo = ImageTk.PhotoImage(pil_image)
            
            canvas.delete("all")
            
            x = canvas_width // 2
            y = canvas_height // 2
            
            canvas.create_image(x, y, image=photo, anchor=tk.CENTER)
            
            if canvas_type == "original":
                self.original_photo = photo
            else:
                self.result_photo = photo
                
        except Exception as e:
            print(f"显示图像失败: {e}")
    
    def update_view(self):
        """更新视图"""
        view_mode = self.view_mode_var.get()
        
        if view_mode == "split":
            self.original_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            self.result_canvas.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
            self.original_label.pack(side=tk.LEFT, before=self.original_canvas)
            self.result_label.pack(side=tk.RIGHT, before=self.result_canvas)
        elif view_mode == "original":
            self.original_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            self.result_canvas.pack_forget()
            self.original_label.pack(side=tk.LEFT, before=self.original_canvas)
            self.result_label.pack_forget()
        elif view_mode == "result":
            self.result_canvas.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
            self.original_canvas.pack_forget()
            self.result_label.pack(side=tk.RIGHT, before=self.result_canvas)
            self.original_label.pack_forget()
        
        if self.current_image is not None:
            self.display_image(self.current_image, "original")
        
        if self.result_image is not None:
            self.display_image(self.result_image, "result")
    
    def start_processing(self):
        """开始处理"""
        if self.processing:
            return
        
        if self.current_image is None:
            messagebox.showwarning("警告", "请先加载一张图像")
            return
        
        self.processing = True
        self.process_btn.config(state='disabled')
        self.progress_var.set(0)
        self.update_status("正在处理...")
        self.log("开始处理图像...")
        
        options = {
            "extract_text": self.ocr_var.get(),
            "restore_image": self.restore_var.get(),
            "enhance_face": self.face_var.get(),
            "inpaint": self.inpaint_var.get(),
        }
        
        def process():
            try:
                self.root.after(0, lambda: self.update_progress(10))
                
                if self.system is None:
                    self.system = PhotoRestorationSystem()
                    self.system.initialize()
                
                self.root.after(0, lambda: self.update_progress(20))
                
                result = self.system.process_image(
                    self.current_image_path,
                    options=options,
                )
                
                self.root.after(0, lambda: self.update_progress(80))
                
                self.root.after(0, lambda: self.handle_processing_result(result))
                
            except Exception as e:
                self.root.after(0, lambda: self.handle_processing_error(str(e)))
        
        thread = threading.Thread(target=process, daemon=True)
        thread.start()
    
    def handle_processing_result(self, result: Dict):
        """处理处理结果"""
        try:
            self.result_image = None
            
            if result.get("final_output_path") and os.path.exists(result["final_output_path"]):
                self.result_image = load_image(result["final_output_path"], mode="bgr")
                self.display_image(self.result_image, "result")
            
            if "ocr" in result.get("steps", {}) and result["steps"]["ocr"].get("success"):
                ocr_text = result["steps"]["ocr"].get("text", "")
                self.ocr_text.config(state='normal')
                self.ocr_text.delete(1.0, tk.END)
                self.ocr_text.insert(tk.END, ocr_text)
                self.ocr_text.config(state='disabled')
                self.log(f"OCR提取完成，文字长度: {len(ocr_text)}")
            else:
                self.ocr_text.config(state='normal')
                self.ocr_text.delete(1.0, tk.END)
                self.ocr_text.insert(tk.END, "未提取到文字或OCR功能未启用")
                self.ocr_text.config(state='disabled')
            
            details_text = "=" * 60 + "\n"
            details_text += "处理详情\n"
            details_text += "=" * 60 + "\n\n"
            details_text += f"输入文件: {result.get('input_path', 'N/A')}\n"
            details_text += f"输出目录: {result.get('output_dir', 'N/A')}\n"
            details_text += f"处理时间: {result.get('timestamp', 'N/A')}\n\n"
            
            steps = result.get("steps", {})
            for step_name, step_result in steps.items():
                status = "✓ 成功" if step_result.get("success") else "✗ 失败"
                details_text += f"[{step_name}]: {status}\n"
                
                if step_result.get("output_path"):
                    details_text += f"  输出: {step_result['output_path']}\n"
                if step_result.get("error"):
                    details_text += f"  错误: {step_result['error']}\n"
            
            self.details_text.config(state='normal')
            self.details_text.delete(1.0, tk.END)
            self.details_text.insert(tk.END, details_text)
            self.details_text.config(state='disabled')
            
            self.update_progress(100)
            self.processing = False
            self.process_btn.config(state='normal')
            
            self.update_status("处理完成!")
            self.log("图像处理完成")
            
            messagebox.showinfo("完成", "图像处理完成!")
            
        except Exception as e:
            self.handle_processing_error(str(e))
    
    def handle_processing_error(self, error: str):
        """处理处理错误"""
        self.processing = False
        self.process_btn.config(state='normal')
        self.update_status(f"处理失败: {error}")
        self.log(f"处理失败: {error}")
        messagebox.showerror("错误", f"处理失败: {error}")
    
    def update_progress(self, value: float):
        """更新进度条"""
        self.progress_var.set(value)
        self.root.update_idletasks()
    
    def update_status(self, message: str):
        """更新状态标签"""
        self.status_label.config(text=message)
    
    def log(self, message: str):
        """添加日志"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_message = f"[{timestamp}] {message}\n"
        
        self.log_text.config(state='normal')
        self.log_text.insert(tk.END, log_message)
        self.log_text.see(tk.END)
        self.log_text.config(state='disabled')
    
    def save_result(self):
        """保存结果"""
        if self.result_image is None:
            messagebox.showwarning("警告", "没有可保存的结果")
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
                save_image(self.result_image, file_path)
                self.log(f"结果已保存到: {file_path}")
                messagebox.showinfo("保存", "结果已保存!")
            except Exception as e:
                messagebox.showerror("错误", f"保存失败: {e}")
    
    def copy_ocr_text(self):
        """复制OCR文字"""
        try:
            text = self.ocr_text.get(1.0, tk.END)
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.log("OCR文字已复制到剪贴板")
            messagebox.showinfo("复制", "文字已复制到剪贴板!")
        except Exception as e:
            messagebox.showerror("错误", f"复制失败: {e}")
    
    def reset(self):
        """重置"""
        self.current_image_path = None
        self.current_image = None
        self.result_image = None
        self.original_photo = None
        self.result_photo = None
        
        self.original_canvas.delete("all")
        self.result_canvas.delete("all")
        
        for widget in [self.info_text, self.ocr_text, self.details_text, self.log_text]:
            widget.config(state='normal')
            widget.delete(1.0, tk.END)
            widget.config(state='disabled')
        
        self.process_btn.config(state='disabled')
        self.progress_var.set(0)
        self.update_status("就绪 | 请选择一张图像开始处理")
        self.log("已重置")
    
    def open_batch_dialog(self):
        """打开批量处理对话框"""
        messagebox.showinfo("提示", "批量处理功能请使用命令行模式:\n\n"
                                   "python main.py -i <输入目录> -o <输出目录> -b\n\n"
                                   "或查看帮助: python main.py -h")
    
    def open_output_dir(self):
        """打开输出目录"""
        try:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            os.startfile(str(OUTPUT_DIR))
            self.log(f"已打开输出目录: {OUTPUT_DIR}")
        except Exception as e:
            messagebox.showerror("错误", f"无法打开目录: {e}")


def main():
    """主函数"""
    if len(sys.argv) > 1:
        from core import PhotoRestorationSystem
        import argparse
        
        parser = argparse.ArgumentParser(
            description="老旧证件照信息提取与智能修复系统"
        )
        parser.add_argument(
            "--input", "-i",
            type=str,
            help="输入图像路径或目录",
            required=True,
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
            help="递归处理子目录",
        )
        parser.add_argument(
            "--gui", "-g",
            action="store_true",
            help="启动GUI界面",
        )
        
        args = parser.parse_args()
        
        if args.gui:
            run_gui()
            return
        
        options = {
            "extract_text": not args.no_ocr,
            "restore_image": not args.no_restore,
            "enhance_face": not args.no_face,
            "inpaint": not args.no_inpaint,
        }
        
        system = PhotoRestorationSystem()
        system.initialize()
        
        if args.batch:
            system.batch_process(
                args.input,
                args.output,
                options=options,
                recursive=args.recursive,
            )
        else:
            system.process_image(
                args.input,
                args.output,
                options=options,
            )
    else:
        run_gui()


def run_gui():
    """运行GUI"""
    root = tk.Tk()
    
    try:
        root.iconbitmap('icon.ico')
    except:
        pass
    
    app = PhotoRestorationApp(root)
    
    def on_close():
        if messagebox.askokcancel("退出", "确定要退出吗?"):
            root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_close)
    
    root.mainloop()


if __name__ == "__main__":
    main()
