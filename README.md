# CoherentClock-SSM

用 MediaPipe 跟踪单人姿态，评估关节活动范围，并在变速和停顿中统计重复动作。桌面端并列显示实时累计与整段复算，点击时间线可回看读数变化时的原帧。

## 本地运行

在项目根目录执行以下命令。示例使用 Python 3.12 和 macOS 终端。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r coherentclock_app/requirements.txt
```

分析视频需要两个模型。可从课程附件复制，或下载 [Pose Landmarker Lite](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task) 和 [MobileNet V3 Small](https://storage.googleapis.com/mediapipe-models/image_embedder/mobilenet_v3_small/float32/1/mobilenet_v3_small.tflite)，保留原文件名，放入 `coherentclock_app/models/`。也可将环境变量 `COHERENTCLOCK_MODEL_DIR` 指向同时含有两个模型的目录。

```bash
python -m coherentclock_app.gui
```

点击 **打开视频** 或拖入本地文件即可分析。示例视频可选。命令行也可直接处理自己的视频，将下方的 `video.mp4` 换为实际路径。

```bash
python -m coherentclock_app.cli video.mp4 --out-json result.json --out-csv frames.csv
```

默认跳过持续定格的画面。复现报告的逐帧设置时，在打开视频前开启 **逐帧分析** 或使用 `--all-frames`。详见[操作与导出说明](coherentclock_app/README.md)。

## 课程示例与复算

源码仓库不包含模型、视频或实验记录。解压课程附件 `CoherentClock-SSM_源码与复现实验.zip`，将其中 `CoherentClock_SSM_提交包/` 下的资源按原相对路径复制到本项目。

| 资源 | 用途 |
| --- | --- |
| `coherentclock_app/models/` | 视频分析所需的两个模型 |
| `samples/` | 变速深蹲、倒立行走与应用测试 |
| `reproduce/*.csv` | 复算主表、对照实验和姿态评估 |

```bash
python -m unittest -v coherentclock_app.tests.test_suite
python reproduce/recompute.py
python reproduce/controls.py
python reproduce/penn.py
```

后三条命令使用逐例记录。若要在两段示例上重新提取特征并计数，运行 `python reproduce/compare.py`。
