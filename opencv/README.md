# 基于 Python + OpenCV + face_recognition 的实时人脸身份识别系统

本项目完成课程作业中的“人脸身份识别”任务，提供从采集、训练到实时识别的完整流程，并兼容当前工程中已经存在的历史数据集。

## 1. 项目结构

```text
opencv/
|-- data/
|   |-- dataset/                 # 原工程中的历史人脸数据
|   |-- faces/                   # 新采集的人脸数据
|   `-- people.json              # 原工程中的人员信息映射
|-- models/
|   `-- face_recognition_model.pkl
|-- src/
|   |-- common.py
|   |-- collect_faces.py
|   |-- train_model.py
|   `-- recognize.py
|-- requirements.txt
`-- README.md
```

## 2. 功能说明

本工程包含以下功能：

1. 使用摄像头采集指定人员的人脸图像，默认采集 20 张。
2. 使用 `face_recognition` 提取人脸特征，训练身份识别模型。
3. 调用摄像头进行实时识别，在视频画面中显示识别结果。
4. 兼容两种训练数据来源：
   - 新采集数据：`data/faces/<name>/*.jpg`
   - 原工程数据：`data/dataset/PersonXX/*.jpg` + `data/people.json`

## 3. 环境要求

当前指定的 Python 环境为：

```powershell
E:\Miniconda\envs\ml\python.exe
```

本项目已经在当前 `ml` 环境中完成过实际安装与训练验证。

Windows 下直接执行 `pip install face_recognition` 往往会卡在 `dlib` 编译，因此推荐直接运行项目内置的一键安装脚本：

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
```

如果你想手动安装，推荐按下面顺序执行：

```powershell
E:\Miniconda\Scripts\conda.exe install -n ml -c conda-forge dlib=20.0.1=cpu_py311h65327d2_0 click -y
E:\Miniconda\envs\ml\python.exe -m pip install --force-reinstall numpy==2.4.4 opencv-python==4.13.0.92
E:\Miniconda\envs\ml\python.exe -m pip install --force-reinstall "setuptools<81"
E:\Miniconda\envs\ml\python.exe -m pip install face_recognition_models==0.3.0 face_recognition==1.3.0 --no-deps
```

## 4. 使用方法

### 4.1 采集新的人脸样本

以采集 `zhangsan` 为例：

```powershell
E:\Miniconda\envs\ml\python.exe .\src\collect_faces.py --name zhangsan --count 20
```

说明：

- 程序会自动打开摄像头。
- 当画面中只检测到 1 张人脸时，程序会自动保存。
- 默认每隔 0.3 秒保存 1 张图片。
- 按 `Q` 可以提前退出。

建议每个人至少采集 10 张以上，并尽量包含不同角度和光照条件。

### 4.2 训练模型

```powershell
E:\Miniconda\envs\ml\python.exe .\src\train_model.py
```

说明：

- 训练脚本会自动读取 `data/faces` 中的新样本。
- 如果 `data/dataset` 中已有原始工程数据，也会一起参与训练。
- 训练完成后，模型保存到 `models/face_recognition_model.pkl`。

### 4.3 启动实时识别

```powershell
E:\Miniconda\envs\ml\python.exe .\src\recognize.py
```

说明：

- 程序会打开摄像头进行实时识别。
- 已识别成功时显示人员姓名。
- 未匹配成功时显示 `Unknown`。
- 按 `Q` 退出程序。

## 5. 常用参数

### 5.1 采集脚本参数

```powershell
E:\Miniconda\envs\ml\python.exe .\src\collect_faces.py --name lisi --count 30 --camera 0 --interval 0.5
```

参数含义：

- `--name`：人员姓名或编号。
- `--count`：采集图片数量。
- `--camera`：摄像头编号。
- `--interval`：两次保存图片的最小时间间隔。

### 5.2 识别脚本参数

```powershell
E:\Miniconda\envs\ml\python.exe .\src\recognize.py --camera 0 --tolerance 0.45 --scale 0.25
```

参数含义：

- `--camera`：摄像头编号。
- `--tolerance`：识别阈值，越小越严格。
- `--scale`：画面缩放比例，越小识别速度越快。

## 6. 实现原理

本系统使用 `face_recognition` 完成人脸身份识别，核心流程如下：

1. 使用摄像头或本地数据集获取人脸图像。
2. 对每张图像进行人脸检测。
3. 提取每张人脸的 128 维特征向量。
4. 将实时画面中的人脸向量与已知人脸向量进行距离比对。
5. 当距离小于阈值时，输出对应身份；否则标记为 `Unknown`。

## 7. 作业撰写建议

你在作业报告里可以这样描述：

- 开发语言：Python
- 核心库：OpenCV、face_recognition、NumPy
- 功能模块：人脸采集模块、模型训练模块、实时识别模块
- 识别方法：基于人脸特征编码和距离匹配的人脸身份识别

## 8. 常见问题

### 8.1 未安装 face_recognition

优先执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
```

不要直接在 Windows 上裸跑 `pip install face_recognition`，否则很容易卡在 `dlib` 编译或包兼容问题上。

### 8.2 摄像头无法打开

可以尝试：

- 检查摄像头是否被其他软件占用。
- 修改 `--camera` 参数，例如 `0` 或 `1`。

### 8.3 识别效果不好

可以尝试：

- 增加每个人的训练图片数量。
- 删除模糊或遮挡严重的样本。
- 调整光照条件。
- 将 `--tolerance` 调整为 `0.40` 到 `0.50` 之间进行测试。
