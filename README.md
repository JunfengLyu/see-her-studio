# 《看见她们》音画工作台

[打开公开演示](https://junfenglyu.github.io/see-her-studio/)。页面可以预览自己选择的影片，也可以用内置试片试听玉纹、素芬、颂莲和苏丽珍的换声结果，或对照五部母片的画面版本并下载 MP4。页面底部的「模型与实验」展示处理架构、波形与留出配对的误差分布。

在「声音吻合」模式，剧照下方的「听原片台词」可播放四个角色各自的原版对白。选中自己片段里的台词并点选角色，点击「试听换声」可以回听单句。给所需台词指定角色后，点击「生成换声影片」，即可预览并下载完整 MP4。首次识别需加载约 239 MB 的 SenseVoice 权重，首次换声需加载约 45 MB 的转换模型和运行时。上传片段的处理在浏览器内完成。

公开页采用 OpenVoice V2 教师的量化转换网络和四个角色的音色向量。浏览器把台词附近的声音一并送入模型，根据原声的能量识别句中停顿，并按短时频带能量抑制尖锐共振和齿音。影片导出复用原视频码流，将经过交叉淡化的台词回填后编码为 AAC。待转换台词区间的中心声场内，背景声可能跟随对白变化。粤语台词换声后经 SenseVoice 复核，必要时降低转换强度或混入部分原声。复核未通过时保留该句原声。

[本地工作台](workbench) 使用同一套界面，并提供说话人聚类、对白分离和即时画面生成。仓库中的视频均为同一段 AIGC 试片及其处理结果，页面角色图和轮播来自所标注的电影剧照。母片、角色参考音轨和训练语料通过本地配置准备。

## 声音与画面

声音管线使用 pyannote 3.0 和 CAM++ 划分说话区间，通过 Silero VAD 修正边界，再用 SenseVoice 转写。OpenVoice V2 的双向流将源潜变量 $z$ 转为目标潜变量 $F_{g_t}^{-1}(F_{g_s}(z))$。蒸馏学生以源角色向量、目标向量及二者的差条件化时序卷积，预测同长度的潜空间残差。训练使用标准化潜空间 MSE 和一阶时间差分误差。波形生成后，按原台词区间交叉淡化并回填。粤语流程复核转写，对应句子可以降低转换强度或保留原声。

四部有声片共提取 503.7 分钟音轨，得到 5,515 个自动标注的说话区间。角色参考通过原片片段核对，全片聚类编号在各批次内有效。全片目录版使用 640 个训练配对和一个 210,752 参数的学生。在同一组 44 个留出配对上，恒等基线、抽样版、全片目录版的标准化潜空间 MSE 分别为 0.759、0.372、0.289。这个实验比较学生对教师潜变量的拟合。玉纹单句的 CAM++ 音色相似度为教师 0.587、抽样版 0.531、全片版 0.500。

音质对照使用同样的两句国语试片和四个目标角色。Seed-VC 使用角色的多段参考对白做零样本音色条件化，保留源台词时长，运行 24 步扩散。两套模型使用相同的后处理。先按 SenseVoice 转写核对台词，再用与原片参考的 CAM++ 余弦相似度选择内置试片的输出。该分数衡量音色接近程度。 [Seed-VC 论文](https://arxiv.org/abs/2411.09943)

| 国语试片 | 转写一致 | 平均音色相似度 |
| --- | ---: | ---: |
| OpenVoice V2 | 8/8 | 0.433 |
| Seed-VC，Whisper-small 与 BigVGAN 版 | 7/8 | 0.482 |
| 逐句择优的展示版本 | 8/8 | 0.493 |

另用一段粤语对白测试两个目标角色。颂莲的 Seed-VC 输出通过了转写复核，苏丽珍的 OpenVoice V2 输出通过复核。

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
