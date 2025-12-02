from flask import Flask, render_template, Response, jsonify
import cv2
from ultralytics import YOLO
import numpy as np
import time
from PIL import Image, ImageDraw, ImageFont

app = Flask(__name__)

# 加载YOLOv8模型
yolo_model = YOLO('yolov8n.pt')

# RTSP流地址
rtsp_url = "rtsp://192.168.71.245:8554/your_stream1"

# 目标类别映射
# 重新分类：行人、非机动车、机动车
class_names = {
    0: '行人',
    1: '自行车',
    2: '汽车',
    3: '摩托车',
    5: '公交车',
    7: '卡车'
}

# 分类映射
category_map = {
    0: '行人',
    1: '非机动车',
    2: '机动车',
    3: '机动车',
    5: '机动车',
    7: '机动车'
}

# 置信度阈值（大于80%才发送通知）
CONFIDENCE_THRESHOLD = 0.8

# 检测计数
detection_counts = {
    '行人': 0,
    '非机动车': 0,
    '机动车': 0
}

# 初始化视频捕获
cap = cv2.VideoCapture(rtsp_url)

# 检测事件队列
detection_events = []

# 图像预处理函数
def preprocess_frame(frame):
    """优化的图像预处理"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    avg_brightness = np.mean(gray)
    
    # 只有在亮度较低时才进行增强处理
    if avg_brightness < 100:
        # 转换为HSV色彩空间，调整亮度
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        
        # 对亮度通道进行直方图均衡化
        v_eq = cv2.equalizeHist(v)
        
        # 合并通道
        hsv_eq = cv2.merge((h, s, v_eq))
        frame = cv2.cvtColor(hsv_eq, cv2.COLOR_HSV2BGR)
        
        # 增加对比度
        alpha = 1.2  # 对比度增益
        beta = 10    # 亮度增益
        frame = cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)
    
    return frame

# 使用PIL在OpenCV图像上绘制中文的函数
def draw_chinese_text(img, text, position, font_size=18, color=(255, 255, 255)):
    """优化的中文绘制函数，确保中文正确显示"""
    # 获取Windows系统中的微软雅黑字体
    font_path = "C:/Windows/Fonts/msyh.ttc"
    
    try:
        # 使用PIL绘制中文，确保正确显示
        # 将OpenCV图像转换为PIL图像
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        
        # 加载字体
        font = ImageFont.truetype(font_path, font_size)
        
        # 绘制文本
        draw.text(position, text, font=font, fill=color)
        
        # 将PIL图像转换回OpenCV图像
        img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        return img_cv
    except Exception as e:
        print(f"绘制中文失败，尝试使用默认字体: {e}")
        # 回退到OpenCV的putText
        return img

# 视频流生成函数
def generate_frames():
    frame_count = 0
    frame_skip = 2  # 增加帧跳间隔，减少处理帧数
    last_detections = []
    
    while True:
        success, frame = cap.read()
        if not success:
            break
        else:
            frame_count += 1
            
            # 帧跳处理
            if frame_count % (frame_skip + 1) == 0:
                # 简化图像预处理，减少计算开销
                processed_frame = frame.copy()
                
                # 使用YOLOv8进行目标检测，优化参数
                results = yolo_model(processed_frame, 
                                   conf=0.3,  # 提高置信度阈值，减少检测数量
                                   iou=0.45,  # 提高IoU阈值
                                   agnostic_nms=True,  # 类别无关的NMS
                                   max_det=20,  # 减少最大检测数量
                                   imgsz=480,  # 降低输入分辨率，提高推理速度
                                   verbose=False  # 关闭详细输出
                                   )
                
                # 保存当前检测结果
                current_detections = []
                
                # 处理检测结果
                for result in results:
                    boxes = result.boxes
                    for box in boxes:
                        # 获取类别ID
                        class_id = int(box.cls[0])
                        
                        # 只处理感兴趣的类别
                        if class_id in class_names:
                            # 获取边界框
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            
                            # 获取置信度
                            confidence = float(box.conf[0])
                            
                            # 获取类别名称
                            class_name = class_names[class_id]
                            
                            # 获取分类（行人、非机动车、机动车）
                            category = category_map[class_id]
                            
                            # 保存检测结果（添加分类信息）
                            current_detections.append((x1, y1, x2, y2, class_id, confidence, class_name, category))
                            
                            # 置信度大于80%时发送通知
                            if confidence >= CONFIDENCE_THRESHOLD:
                                # 更新计数
                                detection_counts[category] += 1
                                
                                # 添加检测事件
                                event = {
                                    'type': 'detection',
                                    'category': category,
                                    'message': f"检测到{category}，置信度: {confidence:.2f}",
                                    'timestamp': time.time()
                                }
                                detection_events.append(event)
                                # 限制事件队列长度
                                if len(detection_events) > 10:
                                    detection_events.pop(0)
                
                # 更新上一次检测结果
                last_detections = current_detections
            
            # 绘制检测结果
            display_frame = frame.copy()
            
            # 简化绘制，减少计算开销
            for detection in last_detections:
                x1, y1, x2, y2, class_id, confidence, class_name, category = detection
                
                # 设置颜色
                if category == '行人':
                    color = (0, 255, 0)  # 绿色
                elif category == '非机动车':
                    color = (255, 255, 0)  # 青色
                else:  # 机动车
                    color = (255, 0, 0)  # 蓝色
                
                # 绘制边界框（简化为2像素）
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
                
                # 使用适中字体标注分类
                category_label = f"{category}"
                
                # 简化文本背景绘制（固定大小）
                cv2.rectangle(display_frame, (x1, y1 - 35), (x1 + 120, y1), color, -1)
                
                # 使用适中字体绘制分类
                display_frame = draw_chinese_text(display_frame, category_label, (x1 + 5, y1 - 10), 24, (255, 255, 255))
                
                # 简化置信度显示
                if confidence >= CONFIDENCE_THRESHOLD:
                    confidence_label = f"{confidence:.2f}"
                    cv2.rectangle(display_frame, (x1, y2), (x1 + 80, y2 + 25), color, -1)
                    display_frame = draw_chinese_text(display_frame, confidence_label, (x1 + 5, y2 + 20), 16, (255, 255, 255))
            
            # 编码为JPEG
            ret, buffer = cv2.imencode('.jpg', display_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            display_frame = buffer.tobytes()
            
            # 生成MJPEG流
            yield (b'--frame\r\n' 
                   b'Content-Type: image/jpeg\r\n\r\n' + display_frame + b'\r\n')

# 获取检测事件
def get_latest_events():
    return detection_events[-5:]  # 返回最近5个事件

# Flask路由
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/events')
def events():
    return jsonify(get_latest_events())

@app.route('/clear_events')
def clear_events():
    global detection_events
    detection_events = []
    return jsonify({'status': 'success'})

@app.route('/counts')
def get_counts():
    global detection_counts
    return jsonify(detection_counts)

@app.route('/reset_counts')
def reset_counts():
    global detection_counts
    detection_counts = {
        '行人': 0,
        '非机动车': 0,
        '机动车': 0
    }
    return jsonify({'status': 'success'})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
