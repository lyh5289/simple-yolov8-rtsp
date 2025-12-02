import cv2
import time
import numpy as np
from ultralytics import YOLO
import psutil

# 测试配置
TEST_DURATION = 30  # 测试持续时间（秒）
FRAME_SKIP_OPTIONS = [0, 1, 2]  # 测试不同的帧跳间隔
CONFIDENCE_THRESHOLDS = [0.2, 0.25, 0.3]  # 测试不同的置信度阈值

# 加载模型
yolo_model = YOLO('yolov8n.pt')

# RTSP流地址
rtsp_url = "rtsp://192.168.71.245:8554/your_stream1"

# 目标类别映射
class_names = {
    0: '行人',
    2: '汽车'
}

# 测试函数
def test_performance(frame_skip, conf_threshold):
    print(f"\n=== 测试配置 ===")
    print(f"- 帧跳间隔: {frame_skip}")
    print(f"- 置信度阈值: {conf_threshold}")
    
    # 初始化视频捕获
    cap = cv2.VideoCapture(rtsp_url)
    
    if not cap.isOpened():
        print(f"无法打开RTSP流: {rtsp_url}")
        return None
    
    print(f"成功连接到RTSP流: {rtsp_url}")
    
    # 初始化统计变量
    frame_count = 0
    processed_frame_count = 0
    detections_count = 0
    humans_count = 0
    cars_count = 0
    
    start_time = time.time()
    process = psutil.Process()
    
    # 内存使用（MB）
    memory_usage = []
    
    last_detections = []
    
    while time.time() - start_time < TEST_DURATION:
        # 读取一帧
        ret, frame = cap.read()
        
        if not ret:
            print("无法获取视频帧，重试...")
            continue
        
        frame_count += 1
        
        # 帧跳处理
        if frame_count % (frame_skip + 1) == 0:
            processed_frame_count += 1
            
            # 图像预处理（简化版）
            processed_frame = frame.copy()
            
            # 模型推理
            results = yolo_model(processed_frame, 
                                conf=conf_threshold,
                                iou=0.35,
                                agnostic_nms=True,
                                max_det=50,
                                imgsz=640,
                                verbose=False)
            
            # 处理检测结果
            current_detections = []
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    class_id = int(box.cls[0])
                    if class_id in class_names:
                        detections_count += 1
                        if class_id == 0:
                            humans_count += 1
                        elif class_id == 2:
                            cars_count += 1
            
            last_detections = current_detections
        
        # 记录内存使用
        memory_usage.append(process.memory_info().rss / 1024 / 1024)  # MB
    
    # 计算统计结果
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    # 帧率
    fps = frame_count / elapsed_time
    processed_fps = processed_frame_count / elapsed_time
    
    # 平均检测数量
    avg_detections = detections_count / processed_frame_count if processed_frame_count > 0 else 0
    avg_humans = humans_count / processed_frame_count if processed_frame_count > 0 else 0
    avg_cars = cars_count / processed_frame_count if processed_frame_count > 0 else 0
    
    # 平均内存使用
    avg_memory = np.mean(memory_usage) if memory_usage else 0
    
    # 释放资源
    cap.release()
    
    # 打印结果
    print(f"=== 测试结果 ===")
    print(f"- 测试持续时间: {elapsed_time:.2f} 秒")
    print(f"- 总帧数: {frame_count}")
    print(f"- 处理帧数: {processed_frame_count}")
    print(f"- 可视帧率: {fps:.2f} FPS")
    print(f"- 处理帧率: {processed_fps:.2f} FPS")
    print(f"- 总检测数: {detections_count}")
    print(f"- 平均每帧检测数: {avg_detections:.2f}")
    print(f"- 平均每帧行人: {avg_humans:.2f}")
    print(f"- 平均每帧汽车: {avg_cars:.2f}")
    print(f"- 平均内存使用: {avg_memory:.2f} MB")
    
    return {
        "frame_skip": frame_skip,
        "conf_threshold": conf_threshold,
        "elapsed_time": elapsed_time,
        "frame_count": frame_count,
        "processed_frame_count": processed_frame_count,
        "fps": fps,
        "processed_fps": processed_fps,
        "detections_count": detections_count,
        "avg_detections": avg_detections,
        "avg_humans": avg_humans,
        "avg_cars": avg_cars,
        "avg_memory": avg_memory
    }

# 运行所有测试
if __name__ == "__main__":
    print("开始性能测试...")
    print(f"测试持续时间: {TEST_DURATION} 秒")
    
    results = []
    
    # 遍历所有测试配置
    for frame_skip in FRAME_SKIP_OPTIONS:
        for conf_threshold in CONFIDENCE_THRESHOLDS:
            result = test_performance(frame_skip, conf_threshold)
            if result:
                results.append(result)
    
    # 打印总结
    print("\n=== 测试总结 ===")
    print(f"{'帧跳间隔':<10} {'置信度':<10} {'可视帧率':<10} {'处理帧率':<10} {'平均检测数':<12} {'内存使用(MB)':<15}")
    print("-" * 70)
    
    for result in results:
        print(f"{result['frame_skip']:<10} {result['conf_threshold']:<10} {result['fps']:<10.2f} {result['processed_fps']:<10.2f} {result['avg_detections']:<12.2f} {result['avg_memory']:<15.2f}")
    
    print("\n性能测试完成!")
