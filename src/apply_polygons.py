import os
import cv2
import json
import glob
import argparse
import numpy as np
import pandas as pd
from datetime import datetime


def load_shape_schedule(csv_path):
    """加载shape时间表"""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Shape时间表文件不存在: {csv_path}")
    
    df = pd.read_csv(csv_path)
    # 按摄像头和时间排序
    df = df.sort_values(['camera', 'date', 'time'])
    
    # 按摄像头分组
    schedule_dict = {}
    for camera in df['camera'].unique():
        camera_df = df[df['camera'] == camera].copy()
        schedule_dict[camera] = camera_df.to_dict('records')
    
    return schedule_dict


def get_shape_for_image(image_filename, camera_name, schedule_dict, is_sample_mode=False):
    """根据图片文件名和时间表确定使用哪个shape"""
    
    if is_sample_mode:
        # Sample模式：直接从文件名提取shape信息
        # 文件名格式: shape_1.jpg, shape_2.png 等
        base_name = os.path.splitext(image_filename)[0]
        if base_name.startswith('shape_'):
            return base_name
        # 对于时间戳命名的sample文件，根据文件名映射
        elif '_' in base_name and len(base_name.split('_')) >= 3:
            # 20251023_160509_4703.jpg -> shape_1 (第一个时间戳文件)
            # 20251023_203531_4703.jpg -> shape_2 (第二个时间戳文件)
            parts = base_name.split('_')
            time_part = parts[1]  # HHMMSS
            hour = int(time_part[:2])
            # 简单规则：16点前用shape_1，16点后用shape_2
            if hour < 16:
                return "shape_1"
            else:
                return "shape_2"
        return "shape_1"  # 默认
    
    # 正常模式：解析文件名: YYYYMMDD_HHMMSS_XXXX.jpg
    try:
        base_name = os.path.splitext(image_filename)[0]
        parts = base_name.split('_')
        if len(parts) < 3:
            return None
        
        image_date = int(parts[0])  # YYYYMMDD
        image_time = int(parts[1][:4])  # HHMM (取前4位)
        
        # 获取该摄像头的时间表
        if camera_name not in schedule_dict:
            return None
        
        camera_schedule = schedule_dict[camera_name]
        
        # 找到适用的shape（找到最后一个时间点小于等于图片时间的记录）
        applicable_shape = None
        for record in camera_schedule:
            record_date = record['date']
            record_time = record['time']
            
            if (record_date < image_date) or (record_date == image_date and record_time <= image_time):
                applicable_shape = record['shape']
            else:
                break
        
        return applicable_shape
        
    except (ValueError, IndexError) as e:
        print(f"警告: 无法解析文件名 {image_filename}: {e}")
        return None


def mask_outside_polygon(image, polygons):
    """
    保留多边形区域内的内容，其余区域变白
    polygons: 多边形列表，每个多边形是一个点的数组
    """
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    
    # 为每个多边形创建掩码
    for polygon in polygons:
        cv2.fillPoly(mask, [polygon], 255)
    
    # 创建白色背景
    white_bg = np.full_like(image, 255)
    
    # 只在掩码区域保留原图像
    result = white_bg.copy()
    result[mask == 255] = image[mask == 255]
    
    return result


def list_images(folder_path, ext="jpg"):
    pattern = f"*.{ext.strip('.')}"
    return sorted(glob.glob(os.path.join(folder_path, pattern)))


def load_polygon_db(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"多边形配置文件不存在: {path}")
    
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            # 转换回numpy数组，支持新的数据结构
            for folder_name in data:
                for shape_name in data[folder_name]:
                    shape_data = data[folder_name][shape_name]
                    if isinstance(shape_data, dict) and "image_file" in shape_data:
                        # 新格式：每个shape包含image_file和region数据
                        for region_key in ["region1", "region2"]:
                            if region_key in shape_data:
                                for i, polygon in enumerate(shape_data[region_key]):
                                    shape_data[region_key][i] = np.array(polygon, dtype=np.int32)
                    elif isinstance(shape_data, list):
                        # 旧格式：直接是polygon数组
                        for i, polygon in enumerate(shape_data):
                            data[folder_name][shape_name][i] = np.array(polygon, dtype=np.int32)
            return data
    except Exception as e:
        raise RuntimeError(f"读取多边形配置文件失败: {e}")


def process_folder_with_schedule(folder_path, out_folder_region1, out_folder_region2, 
                               camera_name, polygon_db, schedule_dict, ext="jpg", 
                               enforce_size=(1920, 1080), overwrite=False, is_sample_mode=False):
    """使用时间表和多边形配置处理文件夹中的所有图片"""
    images = list_images(folder_path, ext=ext)
    # 如果是sample模式，也要包含png文件
    if is_sample_mode:
        png_images = list_images(folder_path, ext="png")
        images.extend(png_images)
        images = sorted(images)
    
    if not images:
        return 0, 0, []

    os.makedirs(out_folder_region1, exist_ok=True)
    os.makedirs(out_folder_region2, exist_ok=True)

    count1 = count2 = 0
    processing_log = []
    
    print(f"  找到 {len(images)} 个图片文件")
    
    for img_path in images:
        img = cv2.imread(img_path)
        if img is None:
            processing_log.append(f"跳过 {os.path.basename(img_path)}: 无法读取图片")
            continue
        if enforce_size and (img.shape[1], img.shape[0]) != enforce_size:
            if not is_sample_mode:  # sample模式不强制尺寸检查
                processing_log.append(f"跳过 {os.path.basename(img_path)}: 尺寸不匹配 {img.shape[1]}x{img.shape[0]}")
                continue

        base_name = os.path.basename(img_path)
        
        # 根据时间表确定使用哪个shape
        shape_name = get_shape_for_image(base_name, camera_name, schedule_dict, is_sample_mode)
        if shape_name is None:
            processing_log.append(f"跳过 {base_name}: 无法确定shape")
            continue
        
        print(f"  处理 {base_name} -> 使用 {shape_name}")
        
        # 获取对应shape的多边形配置
        if camera_name not in polygon_db:
            processing_log.append(f"跳过 {base_name}: 摄像头 {camera_name} 没有多边形配置")
            continue
            
        if shape_name not in polygon_db[camera_name]:
            processing_log.append(f"跳过 {base_name}: 没有找到 {shape_name} 的多边形配置")
            available_shapes = list(polygon_db[camera_name].keys())
            processing_log.append(f"  可用的shape: {available_shapes}")
            continue
        
        shape_config = polygon_db[camera_name][shape_name]
        
        # 获取多边形数据
        if isinstance(shape_config, dict):
            # 新格式
            polygons_region1 = shape_config.get("region1", [])
            polygons_region2 = shape_config.get("region2", [])
        else:
            # 旧格式，假设是region1
            polygons_region1 = shape_config
            polygons_region2 = []
        
        # 处理区域1
        out_path1 = os.path.join(out_folder_region1, base_name)
        if overwrite or not os.path.exists(out_path1):
            if polygons_region1:
                result1 = mask_outside_polygon(img, polygons_region1)
                cv2.imwrite(out_path1, result1)
                count1 += 1
        
        # 处理区域2
        out_path2 = os.path.join(out_folder_region2, base_name)
        if overwrite or not os.path.exists(out_path2):
            if polygons_region2:
                result2 = mask_outside_polygon(img, polygons_region2)
                cv2.imwrite(out_path2, result2)
                count2 += 1
        
        processing_log.append(f"处理 {base_name}: 使用 {shape_name}")

    return count1, count2, processing_log


def apply_polygons_with_schedule(input_dir, output_dir, polygon_json_path, schedule_csv_path,
                               target_folders, ext="jpg", enforce_size=(1920, 1080), overwrite=False, is_sample_mode=False):
    """根据时间表和多边形配置批量处理文件夹"""
    # 加载多边形配置和时间表
    try:
        polygon_db = load_polygon_db(polygon_json_path)
    except Exception as e:
        print(f"加载多边形配置失败: {e}")
        return [], 0, 0, []
    
    if is_sample_mode:
        # Sample模式不需要时间表
        schedule_dict = {}
    else:
        try:
            schedule_dict = load_shape_schedule(schedule_csv_path)
        except Exception as e:
            print(f"加载时间表失败: {e}")
            return [], 0, 0, []
    
    total_processed_region1 = 0
    total_processed_region2 = 0
    summary = []
    detailed_log = []

    for folder_name in target_folders:
        folder_path = os.path.join(input_dir, folder_name)
        if not os.path.exists(folder_path):
            summary.append(f"{folder_name}: 文件夹不存在")
            continue

        # 检查是否有多边形配置
        if folder_name not in polygon_db:
            summary.append(f"{folder_name}: 没有多边形配置，跳过")
            continue

        # 输出文件夹
        out_folder_region1 = os.path.join(output_dir, f"{folder_name}_region1")
        out_folder_region2 = os.path.join(output_dir, f"{folder_name}_region2")

        print(f"正在处理文件夹: {folder_name}")
        try:
            processed1, processed2, log = process_folder_with_schedule(
                folder_path=folder_path,
                out_folder_region1=out_folder_region1,
                out_folder_region2=out_folder_region2,
                camera_name=folder_name,
                polygon_db=polygon_db,
                schedule_dict=schedule_dict,
                ext=ext,
                enforce_size=enforce_size,
                overwrite=overwrite,
                is_sample_mode=is_sample_mode
            )

            if processed1 > 0 or processed2 > 0:
                summary.append(f"{folder_name}: 区域1处理 {processed1} 张, 区域2处理 {processed2} 张")
                total_processed_region1 += processed1
                total_processed_region2 += processed2
            else:
                summary.append(f"{folder_name}: 无可处理图片或跳过（尺寸非{enforce_size[0]}x{enforce_size[1]}）")
            
            detailed_log.extend([f"{folder_name}: {line}" for line in log])
        except Exception as e:
            error_msg = f"{folder_name}: 处理失败 - {str(e)}"
            summary.append(error_msg)
            detailed_log.append(error_msg)
            print(f"处理文件夹 {folder_name} 时出错: {e}")

    return summary, total_processed_region1, total_processed_region2, detailed_log


def main():
    parser = argparse.ArgumentParser(description="根据时间表和多边形配置文件批量处理图片")
    parser.add_argument("--input_dir", default="d:\\Trae_Projects\\IND_5003_homework\\optimised_images\\2025-10-25", help="输入根目录（包含各子文件夹）")
    parser.add_argument("--output_dir", default="d:\\Trae_Projects\\IND_5003_homework\\masked_polygons", help="输出根目录")
    parser.add_argument("--polygon_json", default="d:\\Trae_Projects\\IND_5003_homework\\masked_polygons\\polygons.json", help="多边形配置JSON文件路径")
    parser.add_argument("--schedule_csv", default="d:\\Trae_Projects\\IND_5003_homework\\masked_polygons\\shape_schedule.csv", help="Shape时间表CSV文件路径")
    parser.add_argument("--ext", type=str, default="jpg", help="图片扩展名（默认jpg）")
    parser.add_argument("--overwrite", action="store_true", help="若存在输出文件则覆盖写入")
    parser.add_argument("--width", type=int, default=3840, help="强制图片宽度（默认3840，增强后的尺寸）")
    parser.add_argument("--height", type=int, default=2160, help="强制图片高度（默认2160，增强后的尺寸）")
    parser.add_argument("--sample_mode", action="store_true", help="Sample模式：处理sample_polygons文件夹，直接从文件名识别shape")
    args = parser.parse_args()

    # Sample模式的特殊处理
    if args.sample_mode:
        args.input_dir = "d:\\Trae_Projects\\IND_5003_homework\\sample_polygons"
        args.width = None  # 不强制尺寸检查
        args.height = None
        print("Sample模式：处理sample_polygons文件夹")

    # 获取输入目录的最底层文件夹名称
    input_basename = os.path.basename(os.path.normpath(args.input_dir))
    
    # 在输出目录下创建与输入目录同名的子文件夹
    actual_output_dir = os.path.join(args.output_dir, input_basename)

    # 指定要处理的四个文件夹
    target_folders = [
        "2701_Woodlands_Causeway_to_JB",
        "2702_Woodlands_Checkpoint_to_BKE", 
        "4703_Tuas_Second_Link_to_JB",
        "4713_Tuas_Checkpoint_to_AYE"
    ]

    mode_text = "Sample模式" if args.sample_mode else "时间表模式"
    print(f"基于{mode_text}的多边形区域批量处理工具")
    print("=" * 50)
    print(f"输入目录: {args.input_dir}")
    print(f"输出根目录: {args.output_dir}")
    print(f"实际输出目录: {actual_output_dir}")
    print(f"多边形配置文件: {args.polygon_json}")
    if not args.sample_mode:
        print(f"时间表文件: {args.schedule_csv}")
    if args.width and args.height:
        print(f"图片尺寸: {args.width}x{args.height}")
    else:
        print("图片尺寸: 不限制")
    print("=" * 50)

    try:
        enforce_size = (args.width, args.height) if args.width and args.height else None
        
        summary, total_region1, total_region2, detailed_log = apply_polygons_with_schedule(
            input_dir=args.input_dir,
            output_dir=actual_output_dir,
            polygon_json_path=args.polygon_json,
            schedule_csv_path=args.schedule_csv,
            target_folders=target_folders,
            ext=args.ext,
            enforce_size=enforce_size,
            overwrite=args.overwrite,
            is_sample_mode=args.sample_mode
        )

        print("\n处理完成：")
        for line in summary:
            print(" - " + line)
        print(f"\n总计输出：区域1: {total_region1} 张, 区域2: {total_region2} 张")
        print(f"输出目录：{actual_output_dir}")
        
        # 保存详细日志
        log_file = os.path.join(actual_output_dir, "processing_log.txt")
        os.makedirs(actual_output_dir, exist_ok=True)
        with open(log_file, "w", encoding="utf-8") as f:
            f.write("处理详细日志:\n")
            f.write("=" * 50 + "\n")
            for line in detailed_log:
                f.write(line + "\n")
        print(f"详细日志已保存到: {log_file}")

    except Exception as e:
        print(f"处理失败: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())