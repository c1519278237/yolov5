# PigTrack 单类检测器

[下载本次模型](pig.onnx)（792,105 字节）。c1519278237 从随机初始化训练这份轻量卷积网络，用于测试单机猪群检测、轨迹绘制和标签回放。它输出兼容 YOLOv5 原始张量的框，结构与权重均独立于上游 YOLOv5。没有复用旧项目训练结果或外部模型检查点。

## 数据与授权

Jonathan Henrich、Christian Post、Maximilian Zilke、Parth Shiroya、Emma Chanut、Amir Mollazadeh Yamchi、Ramin Yahyapour、Thomas Kneib、Imke Traulsen，[Benchmarking pig detection and tracking under diverse and challenging conditions](https://doi.org/10.1016/j.compag.2025.111264)，2026。[作者数据页及使用条款](https://huggingface.co/datasets/jonaden/pig-detection-and-tracking) · [PigTrack 序列](https://huggingface.co/datasets/jonaden/pig-detection-and-tracking/tree/main/tracking/PigTrack) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

本次使用了三组公开 JPEG 和人工框。训练时转换坐标、缩放、翻转、平移和调整颜色。实录取 0001 第 81 至 149 帧，按每秒 10 帧编码为无声 H.264 视频，网页推理后再叠加预测框、编号和轨迹。没有在仓库中附带原数据。若转用实录，请同时保留署名、许可、来源与修改说明。此处的自训模型文件也按 CC BY 4.0 提供，署名 c1519278237 并注明上述训练数据来源。代码沿用仓库许可证。

## 实测结果

训练输入为栏舍 1 的 0001 第 1 至 80 帧、栏舍 2 的 0003 全部 246 帧。一次训练共 326 帧，固定 1,600 步，未按测试分数挑选检查点。每帧按预测置信度降序，将预测框分给剩余人工框中 IoU 最大且至少为 0.50 的框。每个人工框最多匹配一次。精确率按 TP / 预测框数计算，召回率按 TP / 人工框数计算。

|输入|帧|人工框|预测框|TP|FP|FN|精确率|召回率|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0001 第 81–149 帧 JPEG|69|895|931|746|185|149|80.13%|83.35%|
|相同 69 帧转 MP4，网页导出标签|69|895|939|745|194|150|79.34%|83.24%|
|栏舍 3 的 0006 全部 JPEG|292|7008|4951|3850|1101|3158|77.76%|54.94%|

前两行用了同一段画面，测试接近训练片段。视频压缩和解码会影响像素，进而改变检测结果。第三行的栏舍、画面尺寸和目标密度都不同，每帧平均有 24 个标注框，召回率明显下降。只有一个额外栏舍，难以单独判断哪种条件造成差异。上述统计仅针对固定阈值下的框检测，不能用于说明跨场景总体表现、mAP 或身份跟踪质量。网页显示的 42 个轨迹段是分配过的编号数，同一只猪可能获得多个编号。

## 离线复现

在仓库根目录安装 web/requirements.txt，使用 Python 3.11。以下命令假设已把所需 ZIP 下载到当前目录，不解包。只做推理时不需要 PyTorch。脚本先核对每份 ZIP 的 SHA-256，再读取已知路径。

- [pigtrack0001.zip](https://huggingface.co/datasets/jonaden/pig-detection-and-tracking/resolve/main/tracking/PigTrack/pigtrack0001.zip)（同源测评和训练）
- [pigtrack0003.zip](https://huggingface.co/datasets/jonaden/pig-detection-and-tracking/resolve/main/tracking/PigTrack/pigtrack0003.zip)（训练）
- [pigtrack0006.zip](https://huggingface.co/datasets/jonaden/pig-detection-and-tracking/resolve/main/tracking/PigTrack/pigtrack0006.zip)（另一栏舍）

~~~sh
python -m unittest web.test_pig web.test_playback -v
python -m web.evaluate_pig --model web/pig/pig.onnx --clip
python -m web.evaluate_pig --model web/pig/pig.onnx --split other_pen
~~~

第二条命令会写入 PigTrack-0001-081-149.mp4。按[启动指南](../README.md)加载模型，在网页选择「模型检测」，仅上传这个 MP4。选择「导出标签」，将下载文件保存为 detected.zip，然后运行以下命令复核网页结果。

~~~sh
python -m web.evaluate_pig --labels detected.zip
~~~

若要重训，另装支持 BF16 的 CUDA 版 PyTorch 2.5.1 和 onnx 1.17.0，执行下列命令。模型输出至当前目录的 pig.onnx，保留随仓库提供的原测试权重。避免覆盖同名文件。重训和转码在不同硬件或依赖版本下会出现差异。

~~~sh
python -m web.train_pig
python -m web.evaluate_pig --model pig.onnx
~~~

## 模型与校验

[训练脚本](../train_pig.py)采用 320×320 输入、9 个卷积块和一个单尺度预测层。40×40 网格预测框中心偏移、宽高和目标分数。训练使用 AdamW，批量 16，OneCycle 最大学习率 0.003，种子 5321。导出时把 640×640 RGB 输入平均池化为 320×320，输出 [1,1600,6]，唯一类别为猪。OpenCV DNN 在 CPU 上推理，置信度阈值 0.25，NMS IoU 0.45。本次训练使用 A40，推理使用 OpenCV 5.0.0。

SHA-256

~~~text
62855805bb2fff864b5ca92dfe0346cf2e33f40c7391f4ba489acd2a0186a051  web/pig/pig.onnx
393322cc55d0d740357394e3ba691f110f70a79710f1fe8224ce9c23a4543b16  pigtrack0001.zip
8d04d84a46f43a0c011469e68cd4a1bd8f2511df27095034b57aebe58df724e2  pigtrack0003.zip
d9669db2cf6c74cea93a86192203ab50ec52d577aee6fde98d6bacc9f02e7592  pigtrack0006.zip
a90813304fc9f5032176ee58bb5449f449238cc509ec97c5df02852d22b0e99f  PigTrack-0001-081-149.mp4
~~~
