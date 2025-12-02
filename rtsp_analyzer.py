import cv2
import time
from PIL import Image
import numpy as np
import requests
import json
from ultralytics import YOLO

# 加载预训练的YOLOv8模型
yolo_model = YOLO('yolov8n.pt')  # 使用nano版本，可根据需要替换为s/m/l/x版本

# 目标类别映射（中文）
class_names = {
    0: '行人',
    2: '汽车'
}  # COCO数据集的类别ID：0=person, 2=car

# 设置中文支持
# 加载真实的微软雅黑字体
font_path = "C:/Windows/Fonts/msyh.ttc"  # 微软雅黑字体路径（Windows系统实际是.ttc格式）
try:
    from PIL import Image, ImageDraw, ImageFont
    # 加载不同大小的字体
    pil_font_small = ImageFont.truetype(font_path, 16)  # 小号字体
    pil_font_medium = ImageFont.truetype(font_path, 24)  # 中号字体
    pil_font_large = ImageFont.truetype(font_path, 32)   # 大号字体
    print("成功加载微软雅黑字体")
    use_pil_font = True
except Exception as e:
    print(f"加载微软雅黑字体失败: {e}")
    print("将使用OpenCV默认字体")
    use_pil_font = False
    # 回退到OpenCV默认字体
    chinese_font = cv2.FONT_HERSHEY_SIMPLEX

# 使用PIL在OpenCV图像上绘制中文的函数
def draw_chinese_text(img, text, position, font_size=16, color=(255, 255, 255), thickness=1):
    """使用PIL在OpenCV图像上绘制中文"""
    if use_pil_font:
        # 将OpenCV图像转换为PIL图像
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        
        # 根据字体大小选择合适的字体
        if font_size <= 16:
            font = pil_font_small
        elif font_size <= 24:
            font = pil_font_medium
        else:
            font = pil_font_large
        
        # 绘制文本
        draw.text(position, text, font=font, fill=color)
        
        # 将PIL图像转换回OpenCV图像
        img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        return img_cv
    else:
        # 回退到OpenCV的putText
        cv2.putText(img, text, position, chinese_font, font_size/20, color, thickness)
        return img

# RTSP流地址
rtsp_url = "rtsp://192.168.71.245:8554/your_stream1"

# 初始化视频捕获
cap = cv2.VideoCapture(rtsp_url)

if not cap.isOpened():
    print(f"无法打开RTSP流: {rtsp_url}")
    exit()

print(f"成功连接到RTSP流: {rtsp_url}")

# 获取一帧
ret, frame = cap.read()

if not ret:
    print("无法获取视频帧")
    cap.release()
    exit()

# 保存当前帧为图像
frame_path = "current_frame.jpg"
cv2.imwrite(frame_path, frame)
print(f"已保存当前帧: {frame_path}")

# 增强的图像分析函数
def analyze_image(image_path):
    # 显示图像基本信息
    image = Image.open(image_path)
    width, height = image.size
    mode = image.mode
    
    print(f"\n图像基本信息:")
    print(f"- 尺寸: {width}x{height}")
    print(f"- 模式: {mode}")
    
    # 1. 色彩分析
    img_array = np.array(image)
    avg_color = np.mean(img_array, axis=(0, 1))
    print(f"\n色彩分析:")
    print(f"- 平均颜色: R={int(avg_color[0])}, G={int(avg_color[1])}, B={int(avg_color[2])}")
    
    # 2. 亮度分析
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    avg_brightness = np.mean(gray)
    print(f"\n亮度分析:")
    print(f"- 平均亮度: {avg_brightness:.2f} (0-255)")
    
    # 3. 使用YOLOv8进行高精度目标检测
    print(f"\nYOLOv8目标检测:")
    
    # 图像预处理，提高低光照条件下的检测效果
    processed_frame = frame.copy()
    
    # 转换为HSV色彩空间，调整亮度
    hsv = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    # 对亮度通道进行直方图均衡化
    v_eq = cv2.equalizeHist(v)
    
    # 合并通道
    hsv_eq = cv2.merge((h, s, v_eq))
    processed_frame = cv2.cvtColor(hsv_eq, cv2.COLOR_HSV2BGR)
    
    # 增加对比度
    alpha = 1.2  # 对比度增益
    beta = 10    # 亮度增益
    processed_frame = cv2.convertScaleAbs(processed_frame, alpha=alpha, beta=beta)
    
    # 优化检测参数，提高在复杂背景和低光照条件下的效果
    results = yolo_model(processed_frame, 
                        conf=0.3,  # 降低置信度阈值，提高检测率
                        iou=0.45,  # IoU阈值
                        agnostic_nms=True,  # 类别无关的NMS
                        max_det=100,  # 最大检测数量
                        verbose=False  # 关闭详细输出
                        )
    
    # 绘制所有检测结果
    detected_frame = frame.copy()
    
    # 统计结果
    humans_detected = 0
    cars_detected = 0
    total_objects = 0
    
    # 处理检测结果
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # 获取类别ID
            class_id = int(box.cls[0])
            
            # 只处理行人和汽车
            if class_id in class_names:
                total_objects += 1
                
                # 获取边界框
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # 获取置信度
                confidence = float(box.conf[0])
                
                # 获取类别名称
                class_name = class_names[class_id]
                
                # 统计数量
                if class_id == 0:  # 行人
                    humans_detected += 1
                    color = (0, 255, 0)  # 绿色
                elif class_id == 2:  # 汽车
                    cars_detected += 1
                    color = (255, 0, 0)  # 蓝色
                
                # 绘制边界框
                cv2.rectangle(detected_frame, (x1, y1), (x2, y2), color, 2)
                
                # 绘制标签和置信度
                label = f"{class_name} {confidence:.2f}"
                
                # 设置字体大小
                font_size = 18
                
                # 估算文本尺寸（使用固定值，实际应用中可根据需要调整）
                text_width = len(label) * 12  # 估算每个字符宽度
                text_height = 20  # 估算文本高度
                
                # 绘制文本背景
                cv2.rectangle(detected_frame, (x1, y1 - text_height - 10), (x1 + text_width, y1), color, -1)
                
                # 使用自定义函数绘制中文文本
                detected_frame = draw_chinese_text(detected_frame, label, (x1, y1 - 8), font_size, (255, 255, 255))
    
    # 保存带检测框的图像
    detected_path = "detected_frame.jpg"
    cv2.imwrite(detected_path, detected_frame)
    print(f"\n已保存带检测框的图像: {detected_path}")
    print(f"- 检测到行人: {humans_detected} 个")
    print(f"- 检测到汽车: {cars_detected} 个")
    print(f"- 总共检测到目标: {total_objects} 个")
    
    # 生成详细描述
    description = []
    description.append(f"RTSP流画面分析结果 ({time.strftime('%Y-%m-%d %H:%M:%S')}):")
    description.append(f"- 图像尺寸: {width}x{height}像素")
    description.append(f"- 整体亮度: {'明亮' if avg_brightness > 127 else '较暗' if avg_brightness > 64 else '昏暗'}")
    
    # YOLOv8检测结果
    description.append(f"- 检测到行人: {humans_detected} 个")
    description.append(f"- 检测到汽车: {cars_detected} 个")
    description.append(f"- 总共检测到目标: {total_objects} 个")
    
    description.append("\n画面整体描述:")
    if humans_detected > 0 or cars_detected > 0:
        description.append(f"  画面中包含 {humans_detected} 个行人和 {cars_detected} 辆汽车")
    else:
        description.append(f"  画面中未检测到行人和汽车")
    
    # 亮度描述
    description.append(f"  图像亮度{'' if avg_brightness > 127 else '较' if avg_brightness > 64 else '非常'}暗")
    
    # 检测精度说明
    description.append("\n检测技术说明:")
    description.append(f"  - 使用YOLOv8深度学习模型进行检测")
    description.append(f"  - 置信度阈值: 0.5")
    description.append(f"  - 只检测行人和汽车两类目标")
    description.append(f"  - 自动添加中文标注和置信度")
    
    # 保存分析结果到文件
    with open("analysis_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(description))
    
    return {
        "image_size": f"{width}x{height}",
        "humans_detected": humans_detected,
        "cars_detected": cars_detected,
        "total_objects": total_objects,
        "avg_brightness": avg_brightness,
        "avg_color": avg_color,
        "description": "\n".join(description),
        "detection_model": "YOLOv8",
        "confidence_threshold": 0.5
    }

# 分析图像
result = analyze_image(frame_path)

# 显示完整分析结果
print(f"\n{result['description']}")

# 释放资源
cap.release()
cv2.destroyAllWindows()

print(f"\n=== 分析完成 ===")
print(f"详细报告已保存到: analysis_report.txt")
print(f"当前帧图像已保存到: {frame_path}")
print(f"检测结果图像已保存到: detected_frame.jpg")