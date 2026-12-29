# 猪群检测与轨迹回放

本机单用户工具。上传 MP4、JPG 或 PNG，选择已有 YOLO 框，或者让本机可信模型生成框。页面支持预览、拖动视频、下载无声 H.264 MP4 或 JPEG、导出逐帧标签和删除结果。视频轨迹只表示相邻画面中的位置关联。

## 启动猪群实拍检测

后端仓库含一份 [792 KB 的自训单类 CNN](pig/README.md)。它输出兼容 YOLOv5 的检测框，使用 CPU 即可离线推理。在后端仓库根目录执行以下 PowerShell 命令。

~~~powershell
python -m pip install -r web/requirements.txt
$env:YOLOV5_ONNX = (Resolve-Path web/pig/pig.onnx).Path
python -m web.app
~~~

在 macOS 或 Linux 上安装相同依赖后，执行 `YOLOV5_ONNX=web/pig/pig.onnx python -m web.app`。打开 <http://127.0.0.1:5000/> 或启动配套的 [Vue 网页](https://github.com/c1519278237/yolov5_frontend)，选择「模型检测」并上传图片或 MP4。

按[模型卡](pig/README.md)可生成实录所用的 PigTrack-0001-081-149.mp4。素材取自 Jonathan Henrich 等 [PigTrack](https://huggingface.co/datasets/jonaden/pig-detection-and-tracking)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）第 0001 组最后 69 帧，转码后由本机模型逐帧检测并叠加轨迹。实测 939 个预测框、42 个轨迹段。轨迹段数无法直接作为猪只数量。

## 不加载模型的标签回放

在仓库根目录使用独立的 Python 3.11 环境。保留仓库原有的 YOLOv5 训练依赖和 GPL-3.0 许可。此网页使用独立依赖，不需要安装完整训练环境。

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS: source .venv/bin/activate
python -m pip install -r web/requirements.txt
python -m web.example
python -m web.app
```

打开 <http://127.0.0.1:5000/>，在「已有标签」中选择 `synthetic-example/sim.mp4` 和 `synthetic-example/labels.zip`，点击「合成轨迹」。示例由代码绘制三个矩形，时长 6 秒，20 fps，预期 120 帧、360 框、3 条轨迹、0 个无框帧。脚本不会覆盖已有示例目录。它不包含真实拍摄内容，也不衡量模型准确率。

## 两种输入

- 已有标签：提交多个 TXT 或一个未加密 ZIP。视频命名为 `clip_1.txt`、`clip_2.txt` 等，也接受 `1.txt`。从 1 起算，前缀统一。没有对应文件的帧或空文件按无框处理。重复号、越界号、混合前缀和非法行会被拒绝。图片只需单个 TXT。每行是 `class x_center y_center width height [confidence]`，类别为非负整数，后续字段归一化到 [0, 1]，宽高必须大于零。示例行 `0 0.5 0.6 0.15 0.1`。
- 本地检测：启动前设置环境变量 `YOLOV5_ONNX` 指向可信的 YOLOv5 兼容 ONNX 文件。需支持单张 640×640 RGB 输入及原始输出 `[1, N, 5 + 类别数]`，框为输入像素坐标。OpenCV DNN 执行前向推理，置信度为目标性乘类别概率，阈值 0.25，同类 NMS IoU 阈值 0.45。只保留置信度最高的 160 个框。未提供模型时明确禁用此模式。服务不接受上传模型，不加载 PyTorch pickle，不下载权重。随仓库提供的模型只有猪这一类，编号为 0。

两条路径均生成可重新提交的 ZIP，每帧一个 `frame_N.txt`，保留可选置信度，空帧也写空文件。轨迹 ID 仅叠加到输出画面。按同类中心距离由小到大做一对一分配，单帧门限取 20 像素与画面对角线 4.5% 的较大值，按间隔帧数放宽。最多容忍连续缺失两帧，恢复时清空尾迹，避免跨空帧连线。每条轨迹最多画 15 段。交叉、遮挡和快速移动可能导致身份交换或重编号。移动镜头和跨镜头跟踪未做补偿。

## 本地 API

`GET /api/status` 返回 `detection`，只检查配置路径和后缀，模型兼容性在首次推理时验证。

`POST /api/jobs` 使用 multipart，字段为 `file`、`mode=labels|detect`。标签模式附加一个或多个同名 `labels` 字段。请求同步处理，成功返回 HTTP 201 和 JSON，含 `id, mode, kind, frames, fps, boxes, tracks, empty_frames, preview_url, download_url, labels_url`。图片的 fps 为 null。所有 URL 相对于服务根目录。

```sh
curl -F mode=labels -F file=@synthetic-example/sim.mp4 -F labels=@synthetic-example/labels.zip http://127.0.0.1:5000/api/jobs
```

| 操作 | 请求 |
| --- | --- |
| 浏览器预览，支持 Range | GET /api/jobs/{id}/preview |
| 下载结果 | GET /api/jobs/{id}/download |
| 下载 YOLO 标签 | GET /api/jobs/{id}/labels |
| 删除结果 | DELETE /api/jobs/{id} |

错误返回 `{code,error}`。格式错误 400，任务不存在 404，处理中 409，传输过大 413，保留数已满 429，缺少本地模型 503。旧版 `POST /upload` 默认检测，成功返回纯文本任务 ID，兼容 `GET /video?path={id}` 和 `/image?path={id}`。路径参数不再接受磁盘文件名。旧版远程开关服务端摄像头的接口已移除。原始实验脚本 `detect.py`、`thetest.py` 保留供研究复查，网页直接走独立 ONNX 推理和逐帧处理，不调用原脚本的全局播放器或监控逻辑。

## 资源和验证边界

- 仅监听本机，关闭调试器。浏览器首选同源，也允许 localhost 或 127.0.0.1 的 5173、8080 开发端口。任务 ID 是临时随机值，任何持有链接的本机进程都可读取对应结果。请勿反向代理到公网或用作多用户鉴权服务。
- 单次总上传上限 96 MiB，标签解压合计 8 MiB，单帧 64 KiB、160 框。单帧长边至多 4096 像素，总像素不超过 4,194,304。视频最多 3600 帧、累计 20 亿像素。优先使用恒定帧率 MP4，输出按解码器报告的平均帧率写入，无声，不保留音频、原始时间戳或元数据。
- 每次写入独立临时目录，文件名由服务生成，ZIP 只读不解包。成功移除上传原件，失败清理任务目录。最多保留 8 个结果，在后续请求时清理一小时前的任务，服务正常退出也会清理。进程异常中止可能残留系统临时文件。
- `python -m unittest web.test_playback -v` 验证标签输入、缺帧、一对一关联、输出和清理。可选安装 `onnx==1.17.0` 后运行相同命令，额外构建固定框测试网络验证 ONNX 前向、合成和导出回放。测试网络只用于接口检查，不提供真实检测质量证据。
