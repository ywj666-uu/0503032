#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
核心处理引擎
整合所有模块，提供统一的处理接口
"""

import os
import sys
from pathlib import Path
from typing import Optional, Union, Tuple, Dict, List, Any
from datetime import datetime

import numpy as np
from PIL import Image
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    OUTPUT_DIR,
    TEMP_DIR,
    OCR_CONFIG,
    RESTORATION_CONFIG,
    FACE_ENHANCE_CONFIG,
    INPAINTING_CONFIG,
    PREPROCESS_CONFIG,
)
from modules import (
    OCRExtractor,
    RestorationPipeline,
    FaceEnhancer,
    Inpainter,
    MaskGenerator,
)
from utils import (
    load_image,
    save_image,
    cv2_to_pil,
    pil_to_cv2,
    get_image_info,
    draw_ocr_results,
    create_comparison_image,
)


class PhotoRestorationSystem:
    """
    老旧证件照信息提取与智能修复系统
    整合OCR、图像修复、人脸增强、缺失补全等功能
    """
    
    def __init__(
        self,
        ocr_config: Dict = None,
        restoration_config: Dict = None,
        face_config: Dict = None,
        inpainting_config: Dict = None,
    ):
        """
        初始化系统
        
        Args:
            ocr_config: OCR配置
            restoration_config: 图像修复配置
            face_config: 人脸增强配置
            inpainting_config: 缺失补全配置
        """
        self.ocr_config = ocr_config or OCR_CONFIG.copy()
        self.restoration_config = restoration_config or RESTORATION_CONFIG.copy()
        self.face_config = face_config or FACE_ENHANCE_CONFIG.copy()
        self.inpainting_config = inpainting_config or INPAINTING_CONFIG.copy()
        
        self.ocr_extractor = None
        self.restoration_pipeline = None
        self.face_enhancer = None
        self.inpainter = None
        self.mask_generator = None
        
        self._initialized = False
    
    def initialize(self, force: bool = False):
        """
        初始化所有模块
        
        Args:
            force: 是否强制重新初始化
        """
        if self._initialized and not force:
            print("系统已初始化")
            return
        
        print("=" * 60)
        print("正在初始化老旧证件照信息提取与智能修复系统...")
        print("=" * 60)
        
        try:
            print("\n[1/4] 初始化OCR模块...")
            self.ocr_extractor = OCRExtractor(
                use_paddleocr=self.ocr_config.get("use_paddleocr", True),
                use_easyocr=self.ocr_config.get("use_easyocr", False),
                config=self.ocr_config,
            )
            print("OCR模块初始化完成")
        except Exception as e:
            print(f"OCR模块初始化警告: {e}")
            self.ocr_extractor = None
        
        try:
            print("\n[2/4] 初始化图像修复模块...")
            self.restoration_pipeline = RestorationPipeline(
                self.restoration_config,
                PREPROCESS_CONFIG.copy(),
            )
            self.restoration_pipeline.initialize()
            print("图像修复模块初始化完成")
        except Exception as e:
            print(f"图像修复模块初始化警告: {e}")
            self.restoration_pipeline = None
        
        try:
            print("\n[3/4] 初始化人脸增强模块...")
            self.face_enhancer = FaceEnhancer(self.face_config)
            self.face_enhancer.initialize()
            print("人脸增强模块初始化完成")
        except Exception as e:
            print(f"人脸增强模块初始化警告: {e}")
            self.face_enhancer = None
        
        try:
            print("\n[4/4] 初始化缺失补全模块...")
            self.inpainter = Inpainter(self.inpainting_config)
            self.mask_generator = MaskGenerator()
            print("缺失补全模块初始化完成")
        except Exception as e:
            print(f"缺失补全模块初始化警告: {e}")
            self.inpainter = None
            self.mask_generator = None
        
        self._initialized = True
        print("\n" + "=" * 60)
        print("系统初始化完成!")
        print("=" * 60)
    
    def process_image(
        self,
        image_path: Union[str, Path],
        output_dir: Union[str, Path] = None,
        options: Dict = None,
    ) -> Dict:
        """
        完整处理一张图像
        
        Args:
            image_path: 输入图像路径
            output_dir: 输出目录
            options: 处理选项
                - extract_text: 是否提取文字 (默认True)
                - restore_image: 是否修复图像 (默认True)
                - enhance_face: 是否增强人脸 (默认True)
                - inpaint: 是否缺失补全 (默认True)
                - save_comparison: 是否保存对比图 (默认True)
                - steps: 各步骤的详细参数
                
        Returns:
            处理结果字典
        """
        if not self._initialized:
            self.initialize()
        
        image_path = str(image_path)
        
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图像文件不存在: {image_path}")
        
        if output_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = OUTPUT_DIR / timestamp
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        default_options = {
            "extract_text": True,
            "restore_image": True,
            "enhance_face": True,
            "inpaint": True,
            "save_comparison": True,
            "steps": {},
        }
        
        if options:
            default_options.update(options)
        options = default_options
        
        filename = os.path.basename(image_path)
        name, ext = os.path.splitext(filename)
        
        print(f"\n开始处理图像: {filename}")
        print(f"输出目录: {output_dir}")
        print("-" * 60)
        
        results = {
            "input_path": image_path,
            "output_dir": str(output_dir),
            "timestamp": datetime.now().isoformat(),
            "steps": {},
            "success": True,
        }
        
        original_img = load_image(image_path, mode="bgr")
        original_info = get_image_info(original_img)
        results["original_info"] = original_info
        
        print(f"原始图像: {original_info['width']}x{original_info['height']}")
        
        current_img = original_img.copy()
        comparison_images = [original_img.copy()]
        comparison_labels = ["原始图像"]
        
        if options.get("inpaint") and self.inpainter:
            print("\n[步骤 1/4] 缺失部分补全...")
            try:
                detect_opts = options.get("steps", {}).get("inpaint", {})
                
                inpaint_result = self.inpainter.inpaint(
                    current_img,
                    auto_detect=True,
                    detect_options=detect_opts,
                )
                
                if inpaint_result["success"]:
                    current_img = inpaint_result["inpainted_image"]
                    
                    inpaint_output = output_dir / f"{name}_inpainted{ext}"
                    save_image(current_img, str(inpaint_output))
                    
                    results["steps"]["inpainting"] = {
                        "success": True,
                        "output_path": str(inpaint_output),
                        "method": inpaint_result["method"],
                    }
                    
                    comparison_images.append(current_img.copy())
                    comparison_labels.append("缺失补全")
                    
                    print("缺失补全完成")
                else:
                    results["steps"]["inpainting"] = {
                        "success": False,
                        "error": inpaint_result.get("error", "未知错误"),
                    }
                    print("缺失补全跳过或失败")
                    
            except Exception as e:
                results["steps"]["inpainting"] = {
                    "success": False,
                    "error": str(e),
                }
                print(f"缺失补全失败: {e}")
        
        if options.get("restore_image") and self.restoration_pipeline:
            print("\n[步骤 2/4] 图像画质修复...")
            try:
                steps = options.get("steps", {}).get("restoration", {})
                
                restored_img = self.restoration_pipeline.process(
                    current_img,
                    steps=steps,
                )
                
                restoration_output = output_dir / f"{name}_restored{ext}"
                save_image(restored_img, str(restoration_output))
                
                current_img = restored_img
                
                results["steps"]["restoration"] = {
                    "success": True,
                    "output_path": str(restoration_output),
                }
                
                comparison_images.append(current_img.copy())
                comparison_labels.append("画质修复")
                
                print("图像画质修复完成")
                
            except Exception as e:
                results["steps"]["restoration"] = {
                    "success": False,
                    "error": str(e),
                }
                print(f"图像画质修复失败: {e}")
        
        if options.get("enhance_face") and self.face_enhancer:
            print("\n[步骤 3/4] 人脸增强...")
            try:
                face_opts = options.get("steps", {}).get("face_enhance", {})
                
                face_result = self.face_enhancer.enhance(
                    current_img,
                    weight=face_opts.get("weight"),
                )
                
                if face_result["success"]:
                    current_img = face_result["enhanced_image"]
                    
                    face_output = output_dir / f"{name}_face_enhanced{ext}"
                    save_image(current_img, str(face_output))
                    
                    results["steps"]["face_enhancement"] = {
                        "success": True,
                        "output_path": str(face_output),
                        "face_count": len(face_result["face_regions"]),
                    }
                    
                    comparison_images.append(current_img.copy())
                    comparison_labels.append("人脸增强")
                    
                    print(f"人脸增强完成，检测到 {len(face_result['face_regions'])} 张人脸")
                else:
                    results["steps"]["face_enhancement"] = {
                        "success": False,
                        "error": "人脸增强失败",
                    }
                    print("人脸增强失败")
                    
            except Exception as e:
                results["steps"]["face_enhancement"] = {
                    "success": False,
                    "error": str(e),
                }
                print(f"人脸增强失败: {e}")
        
        if options.get("extract_text") and self.ocr_extractor:
            print("\n[步骤 4/4] 文字信息提取...")
            try:
                ocr_result = self.ocr_extractor.extract(
                    current_img,
                    return_full_result=True,
                )
                
                ocr_text = ocr_result.get("text", "")
                
                text_output = output_dir / f"{name}_ocr_result.txt"
                with open(text_output, "w", encoding="utf-8") as f:
                    f.write("=" * 60 + "\n")
                    f.write("OCR文字识别结果\n")
                    f.write("=" * 60 + "\n\n")
                    f.write(f"输入图像: {filename}\n")
                    f.write(f"识别时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                    f.write("-" * 60 + "\n")
                    f.write("提取的文字:\n")
                    f.write("-" * 60 + "\n")
                    f.write(ocr_text)
                    f.write("\n\n" + "=" * 60 + "\n")
                
                all_results = []
                for engine_name, engine_results in ocr_result.get("engines", {}).items():
                    for item in engine_results:
                        item["engine"] = engine_name
                        all_results.append(item)
                
                if all_results:
                    ocr_visual = draw_ocr_results(current_img.copy(), all_results)
                    ocr_image_output = output_dir / f"{name}_ocr_visual{ext}"
                    save_image(ocr_visual, str(ocr_image_output))
                else:
                    ocr_image_output = None
                
                results["steps"]["ocr"] = {
                    "success": True,
                    "text": ocr_text,
                    "text_output_path": str(text_output),
                    "image_output_path": str(ocr_image_output) if ocr_image_output else None,
                    "result_count": len(all_results),
                }
                
                print("文字信息提取完成")
                if ocr_text.strip():
                    print(f"提取的文字预览: {ocr_text[:100]}...")
                else:
                    print("未提取到任何文字")
                    
            except Exception as e:
                results["steps"]["ocr"] = {
                    "success": False,
                    "error": str(e),
                }
                print(f"文字信息提取失败: {e}")
        
        final_output = output_dir / f"{name}_final{ext}"
        save_image(current_img, str(final_output))
        results["final_output_path"] = str(final_output)
        
        if options.get("save_comparison") and len(comparison_images) > 1:
            print("\n生成对比图像...")
            try:
                comparison_img = create_comparison_image(
                    comparison_images,
                    comparison_labels,
                    cols=2,
                )
                comparison_output = output_dir / f"{name}_comparison{ext}"
                save_image(comparison_img, str(comparison_output))
                results["comparison_output_path"] = str(comparison_output)
                print("对比图像已生成")
            except Exception as e:
                print(f"生成对比图像失败: {e}")
        
        print("\n" + "-" * 60)
        print(f"处理完成! 结果保存在: {output_dir}")
        print("=" * 60)
        
        return results
    
    def extract_text_only(
        self,
        image_path: Union[str, Path],
        output_path: str = None,
    ) -> Dict:
        """
        仅提取文字信息
        
        Args:
            image_path: 输入图像路径
            output_path: 输出文本文件路径
            
        Returns:
            OCR结果
        """
        if not self._initialized:
            self.initialize()
        
        if self.ocr_extractor is None:
            raise RuntimeError("OCR模块未初始化")
        
        print(f"提取文字信息: {image_path}")
        
        result = self.ocr_extractor.extract(
            str(image_path),
            return_full_result=True,
        )
        
        if output_path and result.get("text"):
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(result["text"])
            print(f"文字已保存到: {output_path}")
        
        return result
    
    def batch_process(
        self,
        input_dir: Union[str, Path],
        output_dir: Union[str, Path] = None,
        options: Dict = None,
        recursive: bool = False,
    ) -> List[Dict]:
        """
        批量处理目录中的所有图像
        
        Args:
            input_dir: 输入目录
            output_dir: 输出目录
            options: 处理选项
            recursive: 是否递归处理子目录
            
        Returns:
            处理结果列表
        """
        from utils import list_images_in_directory
        
        input_dir = Path(input_dir)
        
        if not input_dir.is_dir():
            raise NotADirectoryError(f"不是目录: {input_dir}")
        
        if output_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = OUTPUT_DIR / f"batch_{timestamp}"
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        image_files = list_images_in_directory(str(input_dir), recursive=recursive)
        
        if not image_files:
            print(f"在 {input_dir} 中未找到图像文件")
            return []
        
        print(f"找到 {len(image_files)} 个图像文件")
        print(f"输入目录: {input_dir}")
        print(f"输出目录: {output_dir}")
        
        all_results = []
        
        for i, image_path in enumerate(image_files, 1):
            print(f"\n{'='*60}")
            print(f"[{i}/{len(image_files)}] 处理: {os.path.basename(image_path)}")
            print("=" * 60)
            
            rel_path = os.path.relpath(image_path, str(input_dir))
            file_output_dir = output_dir / os.path.dirname(rel_path)
            
            try:
                result = self.process_image(
                    image_path,
                    output_dir=str(file_output_dir),
                    options=options,
                )
                all_results.append(result)
            except Exception as e:
                print(f"处理失败: {e}")
                all_results.append({
                    "input_path": image_path,
                    "success": False,
                    "error": str(e),
                })
        
        success_count = sum(1 for r in all_results if r.get("success", False))
        print(f"\n{'='*60}")
        print(f"批量处理完成! 成功: {success_count}/{len(all_results)}")
        print("=" * 60)
        
        return all_results


if __name__ == "__main__":
    system = PhotoRestorationSystem()
    system.initialize()
    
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
    
    args = parser.parse_args()
    
    options = {
        "extract_text": not args.no_ocr,
        "restore_image": not args.no_restore,
        "enhance_face": not args.no_face,
        "inpaint": not args.no_inpaint,
    }
    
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
