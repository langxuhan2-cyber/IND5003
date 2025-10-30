import os
import cv2
import json
import glob
import argparse
import numpy as np


# 全局变量用于多边形选择
polygon_points = []
drawing = False
current_image = None
window_name = ""


def mouse_callback(event, x, y, flags, param):
    global polygon_points, drawing, current_image, window_name
    
    if event == cv2.EVENT_LBUTTONDOWN:
        polygon_points.append([x, y])
        drawing = True
        # 在图像上画点
        temp_img = current_image.copy()
        for i, point in enumerate(polygon_points):
            cv2.circle(temp_img, tuple(point), 5, (0, 255, 0), -1)
            if i > 0:
                cv2.line(temp_img, tuple(polygon_points[i-1]), tuple(point), (0, 255, 0), 2)
        cv2.imshow(window_name, temp_img)
    
    elif event == cv2.EVENT_RBUTTONDOWN:
        # 右键完成多边形选择
        if len(polygon_points) >= 3:
            # 连接最后一个点到第一个点
            temp_img = current_image.copy()
            for i, point in enumerate(polygon_points):
                cv2.circle(temp_img, tuple(point), 5, (0, 255, 0), -1)
                if i > 0:
                    cv2.line(temp_img, tuple(polygon_points[i-1]), tuple(point), (0, 255, 0), 2)
            cv2.line(temp_img, tuple(polygon_points[-1]), tuple(polygon_points[0]), (0, 255, 0), 2)
            cv2.imshow(window_name, temp_img)
            drawing = False


def select_polygon_interactive(image, title="左键点击选择多边形顶点，右键完成选择，ESC取消"):
    global polygon_points, drawing, current_image, window_name
    
    polygon_points = []
    drawing = True
    current_image = image.copy()
    window_name = title
    
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 1280, 720)
    cv2.setMouseCallback(title, mouse_callback)
    cv2.imshow(title, image)
    
    print(f"在窗口 '{title}' 中:")
    print("- 左键点击选择多边形顶点")
    print("- 右键完成多边形选择")
    print("- 按R键重新开始绘制")
    print("- 按ESC键取消")
    
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC键
            cv2.destroyWindow(title)
            raise RuntimeError("用户取消了多边形选择")
        elif key == 13:  # Enter键
            if len(polygon_points) >= 3:
                break
        elif key == ord('r') or key == ord('R'):  # R键重绘
            print("重新开始绘制多边形...")
            polygon_points = []
            drawing = True
            cv2.imshow(title, image)  # 恢复原始图像
        elif not drawing and len(polygon_points) >= 3:
            break
    
    cv2.destroyWindow(title)
    
    if len(polygon_points) < 3:
        raise RuntimeError("多边形至少需要3个点")
    
    return np.array(polygon_points, dtype=np.int32)


def list_images(folder_path, ext="jpg"):
    pattern = f"*.{ext.strip('.')}"
    return sorted(glob.glob(os.path.join(folder_path, pattern)))


def load_polygon_db(path):
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                # 转换回numpy数组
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
        except Exception:
            return {}
    return {}


def save_polygon_db(path, db):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # 转换numpy数组为列表以便JSON序列化
    json_data = {}
    for folder_name in db:
        json_data[folder_name] = {}
        for shape_name in db[folder_name]:
            shape_data = db[folder_name][shape_name]
            if isinstance(shape_data, dict) and "image_file" in shape_data:
                # 新格式：每个shape包含image_file和region数据
                json_data[folder_name][shape_name] = {
                    "image_file": shape_data["image_file"]
                }
                for region_key in ["region1", "region2"]:
                    if region_key in shape_data:
                        json_data[folder_name][shape_name][region_key] = []
                        for polygon in shape_data[region_key]:
                            json_data[folder_name][shape_name][region_key].append(polygon.tolist())
            else:
                # 旧格式：直接是region数组
                json_data[folder_name][shape_name] = []
                for polygon in shape_data:
                    json_data[folder_name][shape_name].append(polygon.tolist())
    
    with open(path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)


def create_polygons_for_folders(input_dir, output_json_path, target_folders, ext="jpg"):
    """为指定文件夹创建多边形配置"""
    polygon_db = load_polygon_db(output_json_path)
    
    for folder_name in target_folders:
        folder_path = os.path.join(input_dir, folder_name)
        if not os.path.exists(folder_path):
            print(f"警告: 文件夹 {folder_name} 不存在，跳过")
            continue
        
        # 获取所有图片文件（支持jpg和png）
        jpg_images = list_images(folder_path, ext="jpg")
        png_images = list_images(folder_path, ext="png")
        all_images = jpg_images + png_images
        
        if not all_images:
            print(f"警告: 文件夹 {folder_name} 中没有找到图片，跳过")
            continue
        
        print(f"\n正在为文件夹 {folder_name} 创建多边形配置...")
        print(f"找到 {len(all_images)} 个shape图片")
        
        # 初始化文件夹配置
        if folder_name not in polygon_db:
            polygon_db[folder_name] = {}
        
        # 为每个shape图片创建多边形配置
        for i, image_path in enumerate(all_images):
            shape_name = f"shape_{i+1}"
            image_basename = os.path.basename(image_path)
            
            # 检查是否已经有该shape的配置
            if shape_name in polygon_db[folder_name]:
                print(f"  Shape {shape_name} ({image_basename}) 已有配置，跳过")
                continue
            
            img = cv2.imread(image_path)
            if img is None:
                print(f"警告: 无法读取图片 {image_path}，跳过")
                continue
            
            print(f"\n  正在为 {image_basename} 创建多边形配置...")
            
            try:
                # 为每个shape创建两个区域（相向道路）
                print(f"    为 {image_basename} 选择第一条道路区域:")
                polygon1 = select_polygon_interactive(img, f"道路1 - {image_basename}")
                
                print(f"    为 {image_basename} 选择第二条道路区域:")
                polygon2 = select_polygon_interactive(img, f"道路2 - {image_basename}")
                
                # 保存到数据库
                polygon_db[folder_name][shape_name] = {
                    "image_file": image_basename,
                    "region1": [polygon1],
                    "region2": [polygon2]
                }
                
                print(f"    ✓ 已为 {image_basename} 创建多边形配置")
                
            except RuntimeError as e:
                print(f"    ✗ 创建多边形配置失败: {e}")
                continue
        
        print(f"✓ 文件夹 {folder_name} 处理完成")
    
    # 保存多边形数据库
    save_polygon_db(output_json_path, polygon_db)
    print(f"\n多边形配置已保存到: {output_json_path}")


def select_camera_interactive():
    """交互式选择摄像头"""
    cameras = [
        "2701_Woodlands_Causeway_to_JB",
        "2702_Woodlands_Checkpoint_to_BKE", 
        "4703_Tuas_Second_Link_to_JB",
        "4713_Tuas_Checkpoint_to_AYE"
    ]
    
    print("\n请选择要处理的摄像头:")
    print("0. 处理所有摄像头")
    for i, camera in enumerate(cameras, 1):
        print(f"{i}. {camera}")
    
    while True:
        try:
            choice = input("\n请输入选择 (0-4): ").strip()
            choice_num = int(choice)
            
            if choice_num == 0:
                return cameras  # 返回所有摄像头
            elif 1 <= choice_num <= len(cameras):
                return [cameras[choice_num - 1]]  # 返回选中的摄像头
            else:
                print(f"无效选择，请输入 0-{len(cameras)} 之间的数字")
        except ValueError:
            print("请输入有效的数字")
        except KeyboardInterrupt:
            print("\n用户取消操作")
            return None


def main():
    parser = argparse.ArgumentParser(description="交互式创建多边形区域配置文件")
    parser.add_argument("--input_dir", default="d:\\Trae_Projects\\IND_5003_homework\\sample_polygons", help="输入根目录（包含各子文件夹）")
    parser.add_argument("--output_json", default="d:\\Trae_Projects\\IND_5003_homework\\masked_polygons\\polygons.json", help="输出JSON配置文件路径")
    parser.add_argument("--ext", type=str, default="jpg", help="图片扩展名（默认jpg）")
    parser.add_argument("--camera", type=str, help="指定处理的摄像头文件夹名称，不指定则进入交互式选择")
    parser.add_argument("--no-interactive", action="store_true", help="禁用交互式选择，直接处理所有摄像头")
    args = parser.parse_args()

    # 所有可用的摄像头文件夹
    all_cameras = [
        "2701_Woodlands_Causeway_to_JB",
        "2702_Woodlands_Checkpoint_to_BKE", 
        "4703_Tuas_Second_Link_to_JB",
        "4713_Tuas_Checkpoint_to_AYE"
    ]

    # 根据参数确定要处理的摄像头
    if args.camera:
        # 命令行指定摄像头
        if args.camera in all_cameras:
            target_folders = [args.camera]
            print(f"指定处理摄像头: {args.camera}")
        else:
            print(f"错误: 摄像头 '{args.camera}' 不在可用列表中")
            print(f"可用摄像头: {', '.join(all_cameras)}")
            return
    elif args.no_interactive:
        # 禁用交互式，处理所有摄像头
        target_folders = all_cameras
        print("处理所有摄像头")
    else:
        # 交互式选择摄像头
        target_folders = select_camera_interactive()
        if target_folders is None:
            return
        
        if len(target_folders) == len(all_cameras):
            print("选择处理所有摄像头")
        else:
            print(f"选择处理摄像头: {target_folders[0]}")

    print("\n多边形区域配置创建工具")
    print("=" * 50)
    print("基于sample_polygons文件夹中的样本图片创建多边形配置")
    print("每个shape图片将创建两个多边形区域（相向道路）")
    print(f"目标摄像头: {', '.join(target_folders)}")
    print("使用说明：")
    print("- 左键点击选择多边形顶点")
    print("- 右键完成多边形选择")
    print("- 按R键重新开始绘制")
    print("- 按ESC键取消选择")
    print("=" * 50)

    create_polygons_for_folders(args.input_dir, args.output_json, target_folders, args.ext)
    
    print("\n配置创建完成！")
    print(f"配置文件保存在: {args.output_json}")
    print("\n配置结构说明：")
    print("- 每个摄像头文件夹包含多个shape配置")
    print("- 每个shape包含两个区域（region1和region2）")
    print("- 可用于后续的图像处理和车辆检测")
    print("\n使用示例：")
    print("  交互式选择: python src/create_polygons.py")
    print("  处理所有摄像头: python src/create_polygons.py --no-interactive")
    print("  处理特定摄像头: python src/create_polygons.py --camera 2701_Woodlands_Causeway_to_JB")


if __name__ == "__main__":
    main()