import cv2
import time
from ultralytics import YOLO
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# RTSP流地址
rtsp_url = "rtsp://192.168.71.245:8554/your_stream1"

# 加载预训练的YOLOv8模型
yolo_model = YOLO('yolov8n.pt')  # 使用nano版本，可根据需要替换为s/m/l/x版本

# 目标类别映射（中文）
class_names = {
    0: '行人',
    2: '汽车'
}  # COCO数据集的类别ID：0=person, 2=car

# 颜色映射
colors = {
    0: (0, 255, 0),  # 行人：绿色
    2: (255, 0, 0)   # 汽车：蓝色
}

# 设置中文支持
# 加载真实的微软雅黑字体
font_path = "C:/Windows/Fonts/msyh.ttc"  # 微软雅黑字体路径（Windows系统实际是.ttc格式）
try:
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

# 初始化视频捕获
cap = cv2.VideoCapture(rtsp_url)

if not cap.isOpened():
    print(f"无法打开RTSP流: {rtsp_url}")
    exit()

print(f"成功连接到RTSP流: {rtsp_url}")
print("实时监控 - 按 'q' 键退出")
print("按 's' 键保存当前帧")

# 设置显示窗口
cv2.namedWindow("实时监控 - YOLOv8目标检测", cv2.WINDOW_NORMAL)
cv2.resizeWindow("实时监控 - YOLOv8目标检测", 1280, 720)

frame_count = 0
start_time = time.time()
frame_skip = 2  # 帧跳间隔，每2帧处理一次
last_detections = []  # 保存上一次的检测结果

while True:
    # 读取一帧
    ret, frame = cap.read()
    
    if not ret:
        print("无法获取视频帧，重试...")
        continue
    
    frame_count += 1
    
    # 帧跳处理，提高帧率
    if frame_count % (frame_skip + 1) != 0:
        # 使用上一次的检测结果
        if last_detections:
            detected_frame = frame.copy()
            # 重新绘制上一次的检测结果
            for detection in last_detections:
                x1, y1, x2, y2, class_id, confidence, class_name, color = detection
                # 绘制边界框
                cv2.rectangle(detected_frame, (x1, y1), (x2, y2), color, 2)
                # 绘制标签和置信度
                label = f"{class_name} {confidence:.2f}"
                # 估算文本尺寸
                text_width = len(label) * 12
                text_height = 20
                # 绘制文本背景
                cv2.rectangle(detected_frame, (x1, y1 - text_height - 10), (x1 + text_width, y1), color, -1)
                # 绘制文本
                detected_frame = draw_chinese_text(detected_frame, label, (x1, y1 - 8), 18, (255, 255, 255))
            
            # 显示状态信息
            status_text = f"状态: 正常 | 帧率: {fps:.1f} FPS"
            detected_frame = draw_chinese_text(detected_frame, status_text, (10, 40), 24, (0, 0, 255))
            
            # 显示检测统计
            detection_text = f"行人: {humans_detected} | 汽车: {cars_detected}"
            detected_frame = draw_chinese_text(detected_frame, detection_text, (10, 80), 24, (0, 255, 255))
            
            # 显示当前时间
            time_text = time.strftime("%Y-%m-%d %H:%M:%S")
            detected_frame = draw_chinese_text(detected_frame, time_text, (10, 120), 24, (255, 255, 255))
            
            # 显示检测结果
            cv2.imshow("实时监控 - YOLOv8目标检测", detected_frame)
            
            # 键盘交互
            key = cv2.waitKey(1) & 0xFF
            
            # 按 'q' 键退出
            if key == ord('q'):
                print("退出实时监控")
                break
            
            # 按 's' 键保存当前帧
            elif key == ord('s'):
                save_path = f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(save_path, detected_frame)
                print(f"已保存当前帧: {save_path}")
            
            continue  # 跳过当前帧的完整处理
    
    # 更新帧率
    current_time = time.time()
    fps = frame_count / (current_time - start_time)
    
    # 图像预处理，提高低光照条件下的检测效果
    # 优化预处理步骤，减少计算开销
    processed_frame = frame.copy()
    
    # 简化预处理：只进行必要的亮度和对比度调整
    # 对于低光照条件，只在平均亮度低于阈值时才进行直方图均衡化
    gray = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2GRAY)
    avg_brightness = np.mean(gray)
    
    # 只有在亮度较低时才进行增强处理
    if avg_brightness < 100:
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
    # 对于亮度正常的图像，跳过复杂的预处理，直接使用原始图像
    elif avg_brightness > 200:
        # 对于过亮的图像，适当降低亮度
        alpha = 0.9  # 降低对比度
        beta = -10   # 降低亮度
        processed_frame = cv2.convertScaleAbs(processed_frame, alpha=alpha, beta=beta)
    
    # 使用YOLOv8进行实时目标检测
    # 优化模型参数，提高性能
    results = yolo_model(processed_frame, 
                        conf=0.2,  # 降低整体置信度阈值，提高类似物体检测率
                        iou=0.35,  # 进一步降低IoU阈值，提高检测率
                        agnostic_nms=True,  # 类别无关的NMS
                        max_det=50,  # 减少最大检测数量，降低计算开销
                        imgsz=640,  # 降低输入分辨率，提高推理速度
                        verbose=False  # 关闭详细输出
                        )
    
    # 绘制检测结果
    detected_frame = frame.copy()
    
    # 统计结果
    humans_detected = 0
    cars_detected = 0
    
    # 保存当前检测结果
    current_detections = []
    
    # 处理检测结果
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # 获取类别ID
            class_id = int(box.cls[0])
            
            # 只处理行人和汽车
            if class_id in class_names:
                # 获取边界框
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # 获取置信度
                confidence = float(box.conf[0])
                
                # 获取类别名称
                class_name = class_names[class_id]
                
                # 统计数量
                if class_id == 0:  # 行人
                    humans_detected += 1
                elif class_id == 2:  # 汽车
                    cars_detected += 1
                
                # 获取颜色
                color = colors[class_id]
                
                # 保存检测结果
                current_detections.append((x1, y1, x2, y2, class_id, confidence, class_name, color))
                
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
    
    # 更新上一次检测结果
    last_detections = current_detections.copy()
    
    # 计算帧率
    current_time = time.time()
    fps = frame_count / (current_time - start_time)
    
    # 显示状态信息
    status_text = f"状态: 正常 | 帧率: {fps:.1f} FPS"
    detected_frame = draw_chinese_text(detected_frame, status_text, (10, 40), 24, (0, 0, 255))
    
    # 显示检测统计
    detection_text = f"行人: {humans_detected} | 汽车: {cars_detected}"
    detected_frame = draw_chinese_text(detected_frame, detection_text, (10, 80), 24, (0, 255, 255))
    
    # 显示当前时间
    time_text = time.strftime("%Y-%m-%d %H:%M:%S")
    detected_frame = draw_chinese_text(detected_frame, time_text, (10, 120), 24, (255, 255, 255))
    
    # 显示检测结果
    cv2.imshow("实时监控 - YOLOv8目标检测", detected_frame)
    
    # 键盘交互
    key = cv2.waitKey(1) & 0xFF
    
    # 按 'q' 键退出
    if key == ord('q'):
        print("退出实时监控")
        break
    
    # 按 's' 键保存当前帧
    elif key == ord('s'):
        save_path = f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(save_path, detected_frame)
        print(f"已保存当前帧: {save_path}")

# 释放资源
cap.release()
cv2.destroyAllWindows()
print("程序已结束")
print(f"总共处理了 {frame_count} 帧")
print(f"平均帧率: {frame_count / (time.time() - start_time):.2f} FPS")