# Simple YOLOv8 RTSP 实时目标检测系统

基于 YOLOv8 的实时 RTSP 视频流目标检测系统，支持行人、非机动车、机动车的分类检测和实时监控。

## 功能特点

### 1. 目标检测与分类
- ✅ **行人检测**：准确识别行人目标
- ✅ **非机动车检测**：识别自行车、电瓶车等非机动车
- ✅ **机动车检测**：识别汽车、公交车、卡车等机动车
- ✅ **实时分类标注**：使用不同颜色区分三类目标

### 2. 视频流处理
- ✅ **RTSP 流支持**：支持多种 RTSP 摄像头
- ✅ **实时处理**：低延迟实时检测
- ✅ **视频帧优化**：智能帧跳处理，平衡性能和实时性
- ✅ **图像增强**：自动亮度调整，适应不同光照条件

### 3. 可视化展示
- ✅ **实时监控画面**：Web 界面实时显示
- ✅ **大字标注**：清晰的中文分类标签
- ✅ **置信度显示**：显示检测置信度
- ✅ **计数统计**：实时显示三类目标数量
- ✅ **检测通知**：置信度大于 80% 时发送通知

### 4. Web 应用
- ✅ **响应式设计**：适配不同屏幕尺寸
- ✅ **直观的用户界面**：易于操作
- ✅ **实时通知**：模态弹窗通知
- ✅ **通知历史**：保留最近检测事件

## 技术栈

### 后端
- **Python 3.13**：主要开发语言
- **Flask**：Web 框架
- **YOLOv8**：目标检测模型
- **OpenCV**：图像处理
- **PIL**：中文渲染支持

### 前端
- **HTML5**：页面结构
- **CSS3**：样式设计
- **JavaScript**：交互逻辑
- **AJAX**：实时数据通信

### 模型
- **YOLOv8n**：轻量级检测模型，平衡速度和精度
- **COCO 数据集**：预训练模型

## 项目结构

```
simple-yolov8-rtsp/
├── templates/          # HTML 模板
│   └── index.html      # 主页面
├── analysis_report.txt # 分析报告
├── real_time_motion_detection.py # 传统运动检测
├── real_time_yolo_detection.py   # YOLOv8 实时检测
├── rtsp_analyzer.py    # RTSP 分析脚本
├── test_model_performance.py     # 模型性能测试
├── test_performance_optimized.py # 优化性能测试
├── web_app.py          # Web 应用
└── yolov8n.pt          # YOLOv8 模型
```

## 安装和运行

### 1. 环境准备

```bash
# 创建虚拟环境（可选）
python -m venv venv
# 激活虚拟环境
venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 依赖安装

```bash
pip install opencv-python pillow numpy ultralytics flask psutil
```

### 3. 运行应用

#### 单帧分析
```bash
python rtsp_analyzer.py
```

#### 实时 YOLO 检测
```bash
python real_time_yolo_detection.py
```

#### Web 应用
```bash
python web_app.py
```

Web 应用启动后，访问：http://127.0.0.1:5000

## 使用说明

### 1. RTSP 流配置

修改 `web_app.py` 中的 RTSP 地址：

```python
rtsp_url = "rtsp://your-rtsp-url"
```

### 2. Web 应用功能

- **实时监控**：查看实时视频流和检测结果
- **计数统计**：查看三类目标的实时计数
- **检测通知**：接收高置信度检测通知
- **通知历史**：查看最近检测事件
- **清除通知**：手动清除通知
- **重置计数**：手动重置计数

### 3. 配置选项

修改 `web_app.py` 中的配置参数：

- **置信度阈值**：`CONFIDENCE_THRESHOLD = 0.8`
- **帧跳间隔**：`frame_skip = 2`
- **输入分辨率**：`imgsz=480`
- **最大检测数**：`max_det=20`

## 性能优化

1. **帧跳处理**：减少处理帧数
2. **降低分辨率**：降低输入分辨率
3. **提高置信度阈值**：减少检测数量
4. **优化绘制**：简化绘制逻辑
5. **异步处理**：非阻塞设计

## 技术特点

1. **高效检测**：YOLOv8 模型，高效准确
2. **中文支持**：完善的中文渲染
3. **智能通知**：基于置信度的通知机制
4. **实时计数**：准确的目标计数
5. **响应式设计**：适配不同设备
6. **易于扩展**：模块化设计

## 许可证

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request！

## 联系方式

如有问题，请联系项目维护者。

---

**简单、高效、易用的 YOLOv8 RTSP 实时目标检测系统**