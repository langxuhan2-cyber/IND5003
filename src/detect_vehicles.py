from dataclasses import dataclass
from pathlib import Path
from datetime import datetime
from collections import Counter
import csv
import cv2
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm

@dataclass
class Config:
    model: str = "yolov8x.pt"
    source_root: str = "masked_polygons"
    output_parent: str = "outputs"
    imgsz: int = 1920
    conf: float = 0.15            # 提高置信度阈值，过滤边缘框
    iou: float = 0.05             # 降低 NMS 阈值，减少重复框
    classes: tuple = (2, 3, 5, 7)
    sample_per_dir: int = -1  # -1 表示处理所有图片
    device: int = 0
    half: bool = True
    max_det: int = 2000
    dedup_iou: float = 0.3       # 二次去重阈值（同一车辆的重复框）
    draw_text: bool = True
    font_scale: float = 0.5
    box_thickness: int = 2
    # 新增：TTA 与平铺推理
    flip_tta: bool = True         # 开启水平翻转推理并合并（默认开）
    use_tile: bool = True         # 开启平铺推理（默认开：小目标召回更稳）
    tile_grid: tuple = (2, 2)     # 网格数（列, 行）
    tile_overlap: int = 64        # 切片重叠像素，防止边界漏检

def list_top_dirs(root: Path):
    """列出根目录下的所有子目录，优先处理日期文件夹"""
    all_dirs = [d for d in root.iterdir() if d.is_dir()]
    
    # 分离日期文件夹和其他文件夹
    date_dirs = []
    other_dirs = []
    
    for d in all_dirs:
        # 检查是否是日期格式的文件夹 (YYYY-MM-DD)
        if len(d.name) == 10 and d.name.count('-') == 2:
            try:
                # 尝试解析日期
                datetime.strptime(d.name, '%Y-%m-%d')
                date_dirs.append(d)
            except ValueError:
                other_dirs.append(d)
        else:
            other_dirs.append(d)
    
    # 按日期排序日期文件夹
    date_dirs.sort(key=lambda x: x.name)
    
    # 返回日期文件夹 + 其他文件夹
    return date_dirs + other_dirs

def pick_n_images(dir_path: Path, n: int):
    files = sorted([p for p in dir_path.iterdir()
                    if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png"]])
    if n == -1:  # 处理所有图片
        return files
    return files[:n]

def ensure_output_dirs(parent: Path):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = parent / f"preview_{ts}"
    images_root = out_root / "images"
    images_root.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "vehicle_counts.csv"
    return out_root, images_root, csv_path

def write_header(csv_path: Path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["folder", "image_name", "car", "motorcycle", "bus", "truck", "total"])

def detect_and_save(cfg: Config):
    source_root = Path(cfg.source_root)
    out_parent = Path(cfg.output_parent)
    out_root, images_root, csv_path = ensure_output_dirs(out_parent)
    write_header(csv_path)

    model = YOLO(cfg.model)
    
    # 获取所有顶级目录（包括日期文件夹）
    top_dirs = list_top_dirs(source_root)
    
    print(f"找到 {len(top_dirs)} 个目录:")
    for d in top_dirs:
        print(f"  - {d.name}")
    
    # 处理每个顶级目录
    for top_dir in top_dirs:
        print(f"\n处理目录: {top_dir.name}")
        
        # 如果是日期文件夹，需要进入其子目录（摄像头区域文件夹）
        if len(top_dir.name) == 10 and top_dir.name.count('-') == 2:
            # 日期文件夹，获取其下的摄像头区域文件夹
            subdirs = [d for d in top_dir.iterdir() if d.is_dir()]
            print(f"  找到 {len(subdirs)} 个摄像头区域文件夹")
        else:
            # 非日期文件夹（如sample_polygons），直接获取其子目录
            subdirs = [d for d in top_dir.iterdir() if d.is_dir()]
            print(f"  找到 {len(subdirs)} 个子文件夹")
        
        # 为当前顶级目录创建输出子目录
        top_out = images_root / top_dir.name
        top_out.mkdir(parents=True, exist_ok=True)
        
        # 处理每个子目录中的图片
        for subdir in subdirs:
            imgs = pick_n_images(subdir, cfg.sample_per_dir)
            if not imgs:
                continue
            
            sub_out = top_out / subdir.name
            sub_out.mkdir(parents=True, exist_ok=True)
            
            print(f"    处理 {subdir.name}: {len(imgs)} 张图片")

            for img_path in tqdm(imgs, desc=f"{top_dir.name}/{subdir.name}"):
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    continue
                    
                xyxy, cls_ids, scores = predict_image(model, img_bgr, cfg)

                # 统计
                names = model.names
                from collections import Counter
                classes = [names[cid] for cid in cls_ids]
                cnt = Counter(classes)
                total = sum(cnt.get(k, 0) for k in ["car", "motorcycle", "bus", "truck"])

                # 绘制与保存
                annotated = render_annotated(
                    img_bgr.copy(), xyxy, cls_ids, scores, names,
                    draw_text=cfg.draw_text, font_scale=cfg.font_scale, thickness=cfg.box_thickness
                )
                cv2.imwrite(str(sub_out / img_path.name), annotated)

                # 写 CSV
                with csv_path.open("a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow([
                        f"{top_dir.name}/{subdir.name}", img_path.name,
                        cnt.get("car", 0), cnt.get("motorcycle", 0),
                        cnt.get("bus", 0), cnt.get("truck", 0), total
                    ])

    print(f"\n输出目录: {out_root}")
    print(f"图片标注: {images_root}")
    print(f"统计文件: {csv_path}")

# 在文件中新增辅助函数（放在 detect_and_save 之前）
def iou_xyxy(a, b):
    # a, b: [x1, y1, x2, y2]
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0

def deduplicate_by_iou(xyxy, cls_ids, scores, thr):
    # 仅合并“同类别且 IoU 很高”的重复框
    keep = []
    idxs = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    for i in idxs:
        dup = False
        for k in keep:
            if cls_ids[i] == cls_ids[k] and iou_xyxy(xyxy[i], xyxy[k]) >= thr:
                dup = True
                break
        if not dup:
            keep.append(i)
    return keep

def render_annotated(img_bgr, xyxy, cls_ids, scores, names, draw_text=True, font_scale=0.5, thickness=2):
    for (x1, y1, x2, y2), c, s in zip(xyxy, cls_ids, scores):
        name = names[c]
        if name == "car":
            color = (255, 255, 255)
        elif name == "truck":
            color = (0, 255, 255)
        elif name == "bus":
            color = (255, 0, 255)
        else:
            color = (0, 255, 0)  # motorcycle
        cv2.rectangle(img_bgr, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
        if draw_text:
            label = f"{name} {s:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            y = max(int(y1) - 4, th + 2)
            cv2.rectangle(img_bgr, (int(x1), y - th - 2), (int(x1) + tw + 2, y + 2), color, -1)
            cv2.putText(img_bgr, label, (int(x1) + 2, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1)
    return img_bgr

def gen_tiles(W, H, grid, overlap):
    gx, gy = grid
    tw = int(np.ceil(W / gx))
    th = int(np.ceil(H / gy))
    tiles = []
    for ix in range(gx):
        for iy in range(gy):
            x0 = max(0, ix * tw - overlap)
            y0 = max(0, iy * th - overlap)
            x1 = min(W, (ix + 1) * tw + overlap)
            y1 = min(H, (iy + 1) * th + overlap)
            tiles.append((x0, y0, x1, y1))
    return tiles

def predict_image(model, img, cfg):
    H, W = img.shape[:2]
    all_boxes, all_cls, all_scores = [], [], []

    def infer_and_collect(image, x_off=0, y_off=0, unflip=False):
        results = model.predict(
            source=image,
            imgsz=cfg.imgsz,
            conf=cfg.conf,
            iou=cfg.iou,
            classes=list(cfg.classes),
            max_det=cfg.max_det,
            device=cfg.device,
            half=cfg.half,
            verbose=False
        )
        res = results[0]
        boxes = res.boxes.xyxy.cpu().numpy()
        if unflip:
            # 将翻转坐标映射回原图
            x1 = W - boxes[:, 2]
            x2 = W - boxes[:, 0]
            boxes[:, 0], boxes[:, 2] = x1, x2
        boxes[:, [0, 2]] += x_off
        boxes[:, [1, 3]] += y_off
        cls_ids = res.boxes.cls.cpu().numpy().astype(int)
        scores = res.boxes.conf.cpu().numpy()
        all_boxes.append(boxes)
        all_cls.append(cls_ids)
        all_scores.append(scores)

    # 原图
    infer_and_collect(img)
    # 翻转TTA
    if cfg.flip_tta:
        infer_and_collect(cv2.flip(img, 1), unflip=True)
    # 平铺推理
    if cfg.use_tile:
        for x0, y0, x1, y1 in gen_tiles(W, H, cfg.tile_grid, cfg.tile_overlap):
            crop = img[y0:y1, x0:x1]
            infer_and_collect(crop, x_off=x0, y_off=y0)

    if all_boxes:
        xyxy = np.vstack(all_boxes)
        cls_ids = np.concatenate(all_cls)
        scores = np.concatenate(all_scores)
        # 二次去重
        keep = deduplicate_by_iou(xyxy, cls_ids, scores, cfg.dedup_iou)
        return xyxy[keep], cls_ids[keep], scores[keep]
    else:
        return np.empty((0, 4)), np.empty((0,), dtype=int), np.empty((0,))

if __name__ == "__main__":
    cfg = Config()       # 直接在上方 Config 修改参数即可
    detect_and_save(cfg)