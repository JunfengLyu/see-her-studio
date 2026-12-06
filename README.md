# 《看见她们》音画工作台

[打开公开演示](https://junfenglyu.github.io/see-her-studio/)。页面可以预览自己选择的影片，也可以用内置试片试听玉纹、素芬、颂莲和苏丽珍的换声结果，或对照五部母片的画面版本并下载 MP4。页面底部的「模型与实验」展示处理架构、波形与留出配对的误差分布。

公开页位于 [docs](docs)。在「声音吻合」模式选择本机影片，浏览器会自动识别国语或粤语，并按时码列出可回听的台词。首次识别从公开模型仓库下载约 239 MB 的 SenseVoice 权重，浏览器会尽量缓存。影片和转写均在浏览器内处理。内置演示使用预生成的音画结果。

[本地工作台](workbench) 使用同一套界面，支持说话人聚类与即时音画生成。生成界面固定使用 OpenVoice V2 教师。仓库中的视频均为同一段 AIGC 试片及其处理结果，页面角色图和轮播来自所标注的电影剧照。母片、参考音轨、语料和生成模型权重通过本地配置准备。

## 声音与画面

声音管线使用 pyannote 3.0 和 CAM++ 划分说话区间，通过 Silero VAD 修正边界，再用 SenseVoice 转写。OpenVoice V2 的双向流将源潜变量 $z$ 转为目标潜变量 $F_{g_t}^{-1}(F_{g_s}(z))$。蒸馏学生以源角色向量、目标向量及二者的差条件化时序卷积，预测同长度的潜空间残差。训练使用标准化潜空间 MSE 和一阶时间差分误差。波形生成后，按原台词区间交叉淡化并回填。粤语流程复核转写，对应句子可以降低转换强度或保留原声。

四部有声片共提取 503.7 分钟音轨，得到 5,515 个自动标注的说话区间。角色参考通过原片片段核对，全片聚类编号在各批次内有效。全片目录版使用 640 个训练配对和一个 210,752 参数的学生。在同一组 44 个留出配对上，恒等基线、抽样版、全片目录版的标准化潜空间 MSE 分别为 0.759、0.372、0.289。这个实验比较学生对教师潜变量的拟合。玉纹单句的 CAM++ 音色相似度为教师 0.587、抽样版 0.531、全片版 0.500。

画面管线从母片样本拟合亮度分位数、Lab 色度分布及颗粒强度。按镜头选择参考，在原始帧上调整低频亮度基底、匹配色度并保留原有高频细节。黑白母片使用中性灰阶。原实验输出保留 1280×720、361 帧、帧时间戳和原音频码流。公开页采用 960×540 的播放副本。

## 本地复现

使用 Python 3.12。从仓库根目录运行以下命令。

```sh
cd workbench
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./setup_models.sh
cp sources.example.json sources.local.json
```

在 `sources.local.json` 填入本机母片路径。不同发行版本的时码可能变化。先依据原片确认 `settings.py` 的采样时间和 [角色参考区间](workbench/role_references.json)，然后建库并启动服务。

```sh
.venv/bin/python extract.py
.venv/bin/python catalogue.py
.venv/bin/python roles.py
.venv/bin/python picture.py
./start.sh
```

服务地址为 [127.0.0.1:8765](http://127.0.0.1:8765/)。蒸馏实验可在另一个终端按以下命令复现。第二轮复用第一轮的验证和测试配对。

```sh
.venv/bin/python train_voice.py --training-segments 100 --steps 650
.venv/bin/python catalogue.py --full spring river lantern mood
.venv/bin/python train_voice.py --train-full --training-segments 320 --steps 1300
```

## 模型来源

- 角色音色与生成网络使用 [OpenVoice 源码](https://github.com/myshell-ai/OpenVoice/tree/74a1d147b17a8c3092dd5430504bd83ef6c7eb23) 和 [OpenVoice V2 变声权重](https://huggingface.co/myshell-ai/OpenVoiceV2/tree/main/converter)。
- 台词和音频处理使用 sherpa-onnx 提供的 [SenseVoice](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html)、[说话人分离](https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/models.html)及 [Spleeter](https://k2-fsa.github.io/sherpa/onnx/source-separation/models.html) 模型。
