import cv2
import numpy as np

# RTSP流地址
rtsp_url = "rtsp://192.168.71.245:8554/your_stream1"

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

# 初始化视频捕获
cap = cv2.VideoCapture(rtsp_url)

if not cap.isOpened():
    print(f"无法打开RTSP流: {rtsp_url}")
    exit()

print(f"成功连接到RTSP流: {rtsp_url}")
print("实时监控 - 按 'q' 键退出")

# 创建背景减除器（MOG2算法）
bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=500,  # 历史帧数
    varThreshold=16,  # 方差阈值
    detectShadows=True  # 检测阴影
)

# 设置最小轮廓面积（过滤小物体）
MIN_CONTOUR_AREA = 500

while True:
    # 读取一帧
    ret, frame = cap.read()
    
    if not ret:
        print("无法获取视频帧，重试...")
        continue
    
    # 调整显示尺寸（可选，根据需要调整）
    display_frame = frame.copy()
    # 缩小显示尺寸以提高性能
    # display_frame = cv2.resize(frame, (1280, 720))
    
    # 应用背景减除
    fg_mask = bg_subtractor.apply(display_frame)
    
    # 去除阴影（可选，根据需要调整阈值）
    _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
    
    # 形态学操作，去除噪点
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
    
    # 查找轮廓
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 框出移动的物体
    motion_detected = False
    for contour in contours:
        # 计算轮廓面积
        area = cv2.contourArea(contour)
        
        # 过滤小面积轮廓
        if area > MIN_CONTOUR_AREA:
            motion_detected = True
            # 获取轮廓的边界框
            x, y, w, h = cv2.boundingRect(contour)
            
            # 绘制矩形框
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # 计算中心点并绘制
            center_x = x + w // 2
            center_y = y + h // 2
            cv2.circle(display_frame, (center_x, center_y), 5, (0, 0, 255), -1)
            
            # 显示面积
            display_frame = draw_chinese_text(display_frame, f"Area: {int(area)}", (x, y - 8), 16, (0, 255, 0))
    
    # 显示状态信息
    status_text = f"状态: {'检测到移动' if motion_detected else '静止'}"
    display_frame = draw_chinese_text(display_frame, status_text, (10, 40), 24, (0, 0, 255))
    
    # 显示时间
    current_time = cv2.getTickCount() / cv2.getTickFrequency()
    display_frame = draw_chinese_text(display_frame, f"时间: {current_time:.1f}s", (10, 80), 24, (0, 0, 255))
    
    # 显示原始视频和前景掩码
    cv2.imshow("实时监控 - 移动检测", display_frame)
    cv2.imshow("前景掩码", fg_mask)
    
    # 按 'q' 键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("退出实时监控")
        break

# 释放资源
cap.release()
cv2.destroyAllWindows()
print("程序已结束")