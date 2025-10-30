import os
import cv2
import torch
import argparse
import numpy as np
from PIL import Image
import glob
from pathlib import Path
import time

class ImageEnhancer:
    def __init__(self, model_name='RealESRGAN_x4plus', device='auto'):
        """
        初始化图像增强器
        
        Args:
            model_name: 模型名称，可选 'RealESRGAN_x4plus', 'RealESRGAN_x2plus', 'RealESRGAN_x4plus_anime_6B'
            device: 设备类型，'auto', 'cuda', 'cpu'
        """
        self.model_name = model_name
        
        # 自动选择设备
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            
        print(f"使用设备: {self.device}")
        
        # 尝试导入Real-ESRGAN
        try:
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer
            self.RealESRGANer = RealESRGANer
            self.RRDBNet = RRDBNet
            self.realesrgan_available = True
        except ImportError as e:
            print(f"错误: Real-ESRGAN未安装或导入失败: {e}")
            print("请先安装Real-ESRGAN相关依赖包")
            raise ImportError("Real-ESRGAN is required but not available")
            
        self.upsampler = None
        self._init_model()
    
    def _init_model(self):
        """初始化模型"""
        try:
            # 模型配置
            model_configs = {
                'RealESRGAN_x4plus': {
                    'model_path': 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
                    'scale': 4,
                    'num_in_ch': 3,
                    'num_out_ch': 3,
                    'num_feat': 64,
                    'num_block': 23,
                    'num_grow_ch': 32
                },
                'RealESRGAN_x2plus': {
                    'model_path': 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth',
                    'scale': 2,
                    'num_in_ch': 3,
                    'num_out_ch': 3,
                    'num_feat': 64,
                    'num_block': 23,
                    'num_grow_ch': 32
                },
                'RealESRGAN_x4plus_anime_6B': {
                    'model_path': 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth',
                    'scale': 4,
                    'num_in_ch': 3,
                    'num_out_ch': 3,
                    'num_feat': 64,
                    'num_block': 6,
                    'num_grow_ch': 32
                }
            }
            
            config = model_configs.get(self.model_name, model_configs['RealESRGAN_x4plus'])
            
            # 创建模型
            model = self.RRDBNet(
                num_in_ch=config['num_in_ch'],
                num_out_ch=config['num_out_ch'],
                num_feat=config['num_feat'],
                num_block=config['num_block'],
                num_grow_ch=config['num_grow_ch'],
                scale=config['scale']
            )
            
            # 初始化RealESRGANer
            self.upsampler = self.RealESRGANer(
                scale=config['scale'],
                model_path=config['model_path'],
                model=model,
                tile=0,  # 如果GPU内存不足，可以设置为512或256
                tile_pad=10,
                pre_pad=0,
                half=True if self.device.type == 'cuda' else False,
                device=self.device
            )
            
            print(f"成功加载 {self.model_name} 模型")
            
        except Exception as e:
            print(f"加载Real-ESRGAN模型失败: {e}")
            raise RuntimeError(f"Failed to initialize Real-ESRGAN model: {e}")
    
    def enhance_image(self, image_path, output_path, keep_original_scale=True, target_size=None):
        """
        增强单张图像
        
        Args:
            image_path: 输入图像路径
            output_path: 输出图像路径
            keep_original_scale: 是否保持原始放大倍数（True=保持AI放大结果，False=强制调整到target_size）
            target_size: 目标尺寸 (width, height)，仅在keep_original_scale=False时使用
        
        Returns:
            bool: 是否成功处理
        """
        try:
            # 读取图像
            img = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if img is None:
                print(f"无法读取图像: {image_path}")
                return False
            
            original_height, original_width = img.shape[:2]
            print(f"原始尺寸: {original_width}x{original_height}")
            
            # 使用Real-ESRGAN进行超分辨率
            output, _ = self.upsampler.enhance(img, outscale=None)
            enhanced_img = output
            enhanced_height, enhanced_width = enhanced_img.shape[:2]
            print(f"AI增强后尺寸: {enhanced_width}x{enhanced_height}")
            
            # 如果需要强制调整到目标尺寸
            if not keep_original_scale and target_size:
                if (enhanced_width, enhanced_height) != target_size:
                    enhanced_img = cv2.resize(enhanced_img, target_size, interpolation=cv2.INTER_LANCZOS4)
                    print(f"强制调整到目标尺寸: {target_size[0]}x{target_size[1]}")
            
            # 确保输出目录存在
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # 保存图像
            success = cv2.imwrite(output_path, enhanced_img)
            if success:
                final_height, final_width = enhanced_img.shape[:2]
                print(f"增强完成: {output_path} (最终尺寸: {final_width}x{final_height})")
                return True
            else:
                print(f"保存图像失败: {output_path}")
                return False
                
        except Exception as e:
            print(f"处理图像时出错 {image_path}: {e}")
            return False
    
    def enhance_folder(self, input_dir, output_dir, target_size=(1920, 1080), 
                      image_extensions=('jpg', 'jpeg', 'png', 'bmp', 'tiff')):
        """
        增强文件夹中的所有图像
        
        Args:
            input_dir: 输入目录
            output_dir: 输出目录
            target_size: 目标尺寸 (width, height)
            image_extensions: 支持的图像扩展名
        
        Returns:
            dict: 处理统计信息
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        
        if not input_path.exists():
            print(f"输入目录不存在: {input_dir}")
            return {'success': 0, 'failed': 0, 'total': 0}
        
        # 创建输出目录
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 查找所有图像文件
        image_files = []
        for ext in image_extensions:
            image_files.extend(input_path.glob(f"*.{ext}"))
            image_files.extend(input_path.glob(f"*.{ext.upper()}"))
        
        if not image_files:
            print(f"在 {input_dir} 中未找到图像文件")
            return {'success': 0, 'failed': 0, 'total': 0}
        
        print(f"找到 {len(image_files)} 个图像文件")
        
        success_count = 0
        failed_count = 0
        
        for i, img_file in enumerate(image_files, 1):
            print(f"\n处理 ({i}/{len(image_files)}): {img_file.name}")
            
            # 构建输出文件路径
            output_file = output_path / img_file.name
            
            # 增强图像
            if self.enhance_image(str(img_file), str(output_file), target_size):
                success_count += 1
            else:
                failed_count += 1
        
        stats = {
            'success': success_count,
            'failed': failed_count,
            'total': len(image_files)
        }
        
        print(f"\n处理完成:")
        print(f"成功: {success_count}")
        print(f"失败: {failed_count}")
        print(f"总计: {len(image_files)}")
        
        return stats
    
    def enhance_directory_structure(self, input_root, output_root, target_size=(1920, 1080)):
        """
        增强整个目录结构中的图像
        
        Args:
            input_root: 输入根目录
            output_root: 输出根目录
            target_size: 目标尺寸 (width, height)
        
        Returns:
            dict: 总体处理统计信息
        """
        input_root_path = Path(input_root)
        output_root_path = Path(output_root)
        
        if not input_root_path.exists():
            print(f"输入根目录不存在: {input_root}")
            return {'success': 0, 'failed': 0, 'total': 0}
        
        total_stats = {'success': 0, 'failed': 0, 'total': 0}
        
        # 遍历所有子目录（日期文件夹）
        for date_dir in input_root_path.iterdir():
            if date_dir.is_dir():
                print(f"\n处理日期目录: {date_dir.name}")
                
                # 构建对应的输出日期目录
                output_date_dir = output_root_path / date_dir.name
                
                # 遍历日期目录下的所有子目录（摄像头文件夹）
                for camera_dir in date_dir.iterdir():
                    if camera_dir.is_dir():
                        print(f"  处理摄像头目录: {camera_dir.name}")
                        
                        # 构建对应的输出摄像头目录
                        output_camera_dir = output_date_dir / camera_dir.name
                        
                        # 处理摄像头目录中的图像
                        stats = self.enhance_folder(str(camera_dir), str(output_camera_dir), target_size)
                        
                        # 累计统计
                        total_stats['success'] += stats['success']
                        total_stats['failed'] += stats['failed']
                        total_stats['total'] += stats['total']
        
        print(f"\n总体处理完成:")
        print(f"成功: {total_stats['success']}")
        print(f"失败: {total_stats['failed']}")
        print(f"总计: {total_stats['total']}")
        
        return total_stats


def install_dependencies():
    """安装必要的依赖包"""
    import subprocess
    import sys
    
    packages = [
        'torch',
        'torchvision',
        'opencv-python',
        'Pillow',
        'numpy'
    ]
    
    # Real-ESRGAN相关包
    realesrgan_packages = [
        'basicsr',
        'facexlib',
        'gfpgan',
        'realesrgan'
    ]
    
    print("正在安装基础依赖包...")
    for package in packages:
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
            print(f"✓ {package} 安装成功")
        except subprocess.CalledProcessError:
            print(f"✗ {package} 安装失败")
    
    print("\n正在安装Real-ESRGAN相关包...")
    for package in realesrgan_packages:
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
            print(f"✓ {package} 安装成功")
        except subprocess.CalledProcessError:
            print(f"✗ {package} 安装失败")
    
    print("\n依赖包安装完成！")


def main():
    parser = argparse.ArgumentParser(description="图像超分辨率增强工具")
    parser.add_argument("--input_dir", 
                       default="d:\\Trae_Projects\\IND_5003_homework\\temple", 
                       help="输入根目录")
    parser.add_argument("--output_dir", 
                       default="d:\\Trae_Projects\\IND_5003_homework\\optimised_images", 
                       help="输出根目录")
    parser.add_argument("--model", 
                       default="RealESRGAN_x2plus", 
                       choices=['RealESRGAN_x4plus', 'RealESRGAN_x2plus', 'RealESRGAN_x4plus_anime_6B'],
                       help="使用的模型")
    parser.add_argument("--width", type=int, default=1920, help="目标宽度（仅在--force_resize时使用）")
    parser.add_argument("--height", type=int, default=1080, help="目标高度（仅在--force_resize时使用）")
    parser.add_argument("--force_resize", action="store_true", help="强制调整到目标尺寸，否则保持AI增强的原始分辨率")
    parser.add_argument("--device", default="auto", choices=['auto', 'cuda', 'cpu'], help="计算设备")
    parser.add_argument("--install_deps", action="store_true", help="安装依赖包")
    parser.add_argument("--test_single", type=str, help="测试单张图像的路径")
    parser.add_argument("--output_single", type=str, help="单张图像输出路径（可选）")
    
    args = parser.parse_args()
    
    if args.install_deps:
        install_dependencies()
        return
    
    # 单张图像测试模式
    if args.test_single:
        print("单张图像测试模式")
        print("=" * 50)
        print(f"输入图像: {args.test_single}")
        print(f"使用模型: {args.model}")
        print(f"目标尺寸: {args.width}x{args.height}")
        print(f"计算设备: {args.device}")
        print("=" * 50)
        
        # 创建图像增强器
        enhancer = ImageEnhancer(model_name=args.model, device=args.device)
        
        # 确定输出路径
        if args.output_single:
            output_path = args.output_single
        else:
            # 自动生成输出路径
            input_path = Path(args.test_single)
            output_path = input_path.parent / f"{input_path.stem}_enhanced{input_path.suffix}"
        
        # 开始处理
        start_time = time.time()
        
        success = enhancer.enhance_image(
            image_path=args.test_single,
            output_path=str(output_path),
            keep_original_scale=not args.force_resize,
            target_size=(args.width, args.height) if args.force_resize else None
        )
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        if success:
            print(f"\n✓ 处理成功!")
            print(f"输出文件: {output_path}")
            print(f"处理耗时: {processing_time:.2f} 秒")
        else:
            print(f"\n✗ 处理失败!")
        
        return
    
    print("图像超分辨率增强工具")
    print("=" * 50)
    print(f"输入目录: {args.input_dir}")
    print(f"输出目录: {args.output_dir}")
    print(f"使用模型: {args.model}")
    print(f"目标尺寸: {args.width}x{args.height}")
    print(f"计算设备: {args.device}")
    print("=" * 50)
    
    # 创建图像增强器
    enhancer = ImageEnhancer(model_name=args.model, device=args.device)
    
    # 开始处理
    start_time = time.time()
    
    stats = enhancer.enhance_directory_structure(
        input_root=args.input_dir,
        output_root=args.output_dir,
        target_size=(args.width, args.height)
    )
    
    end_time = time.time()
    processing_time = end_time - start_time
    
    print(f"\n处理耗时: {processing_time:.2f} 秒")
    
    if stats['total'] > 0:
        success_rate = (stats['success'] / stats['total']) * 100
        print(f"成功率: {success_rate:.1f}%")


if __name__ == "__main__":
    main()