# 基于语音特征的智能家居语音指令识别

《语音信号处理》课程大作业第 26 题（进阶级，分类）。

组员：周俊毅（24001360412）、董佳宝（24001360409）；班级、实际分工、提交日期待成员确认。

本项目在 Google Speech Commands v0.02 上选取 10 个智能家居相关英文指令（`on, off, yes, no, up, down, stop, go, left, right`），比较 **SVM（MFCC 统计特征）** 与 **小型 CNN（对数 Mel 谱）**，并提供可录音或上传 wav 的演示界面。

> **草稿与诚信提醒：**代码及报告由 AI 协助生成，待学生独立复核和修改；若课程仅允许 AI 辅助调试/润色，当前内容不能直接当作独立完成作品提交。

## 环境要求

- Windows 10/11，Python 3.12～3.13（固定依赖要求 Python ≥3.12）（推荐使用项目内虚拟环境，不要改动系统全局包）
- 磁盘约预留 8 GB（压缩包 2.3 GB + 10 类解压约 1.2 GB + 特征缓存）
- 训练可在 CPU 上完成；若有 NVIDIA GPU，PyTorch 会自动使用

## 安装（Windows）

在命令提示符或 PowerShell 中执行：

```bat
cd /d D:\homework\yuyin\hw26_smart_home
python -m venv .venv
.venv\Scripts\activate
python -m pip install -U pip
pip install -r requirements.txt
```

安装 PyTorch 若较慢，可以使用官方 CPU 轮子（演示与再训练都够用）：

```bat
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

若下载数据或安装包失败，校园网通常需要代理。可先在当前终端设置 `HTTP_PROXY` / `HTTPS_PROXY` 后再重试。

## 一键复现

随机种子固定为 **42**。测试集只在评估步骤使用一次，不参与调参。已交付的结果有评估锁；如需从头复现，请将代码复制到新的空项目目录后运行，勿把重新训练后的模型与本次测试指标混用。

```bat
cd /d D:\homework\yuyin\hw26_smart_home
.venv\Scripts\activate
python run_all.py
```

分步命令（与一键脚本等价）：

```bat
python -m src.download_data
python -m src.prepare_splits
python -m src.time_freq_analysis
python -m src.features
python -m src.audit_data
python -m src.feature_viz
python -m src.train_svm
python -m src.train_cnn
python -m src.evaluate
python -m src.error_analysis
```

CNN 训练会写入 `models/cnn_last.pt`，宿舍断电后可续训：

```bat
python -m src.train_cnn --resume
```

提交包中已包含训练好的权重、评估图表与报告草稿。若只想启动演示、不重新训练，可跳过下载与训练，直接看下一节。重新训练前请确认数据已按官方列表划分。

## 启动演示（独立网页，不是 Gradio 换肤）

```bat
cd /d D:\homework\yuyin\hw26_smart_home
.venv\Scripts\python.exe app\demo.py
```

或双击 `run_demo.bat`。打开 `http://127.0.0.1:7860`。

- 原生 HTML/CSS/JavaScript 工作台，FastAPI 直接调用 `src.predict`，无需 npm 或 React 构建。
- 中文录音按钮：浏览器 WebAudio 采集并生成单声道 PCM WAV，不依赖 ffmpeg。浏览器需允许 localhost 麦克风权限；拒绝授权时仍可上传或点公开样本。
- 拖入/选择 WAV（≤2MB、≤8秒、8–96kHz、单/双声道），上传或结束录音后自动识别。超长现场录音只选能量最高的连续1秒；这只是现场输入整理，不改动正式数据或测试协议。
- 十条公开验证集样本点击即识别。主结果、CNN/SVM Top3紧邻展示，完整10类概率折叠；波形和Mel图在“实验记录”页按当前真实输入绘制。
- SVG客厅根据CNN主预测演示灯光、窗帘或移动；**模拟，不控制真实设备**。无关词不能可靠拒识，置信度不构成安全控制保证。
- 后端只接受RIFF/WAVE，检查大小、采样率、声道、时长与非有限值；文件内存解码、不执行外部命令，UploadFile在finally关闭。上传不保留副本；浏览器临时ObjectURL换音频/关闭页面时释放。
- 本地监听，不开放公网分享；模型无需完整数据集即可运行。

HTTP验收：启动网页后运行 `.venv\Scripts\python.exe tools\verify_web.py`。该脚本只测公开验证样本，不重评测试集。结果写入 `results/ui/custom_web_windows_api.json`。

主要文件：`app/server.py`（HTTP/校验/推理）、`app/web/index.html`、`app/web/style.css`、`app/web/app.js`。JSON接口为 `GET /api/status`、`POST /api/predict`（multipart字段file）、`POST /api/samples/{word}/predict`。

旧Gradio页面与样式保留于 `app/legacy/gradio_console/`，默认Gradio基线保留于 `app/legacy/demo_gradio_default.py`；独立备份及Git回滚说明见 `app/legacy/README.md`。旧版Gradio Client接口不是新JSON接口，验收请使用 `tools/verify_web.py`。

## 数据与划分

- 数据集：Google Speech Commands v0.02  
  官方地址：https://download.tensorflow.org/data/speech_commands_v0.02.tar.gz  
  备用：https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz  
  压缩包 SHA-256：`af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58`
- 论文：Warden, P. (2018). Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition. https://arxiv.org/abs/1804.03209
- 本项目只解压上述 10 类指令，以及 `validation_list.txt`、`testing_list.txt`、`LICENSE`、`README.md`
- **训练 / 验证 / 测试严格按官方 `validation_list.txt` 与 `testing_list.txt` 划分**；未出现在两份列表中的样本归入训练集
- 文件名形如 `<speaker_id>_nohash_<index>.wav`。`src/prepare_splits.py` 会按说话人 ID 检查三个集合是否交叠；若发现泄漏会按说话人整体重分配，并写入 `data/splits/split_report.json`
- 特征缓存与增强（时间平移）只在各自集合内部生成，不会跨组

若自动下载失败，请把压缩包手动放到 `data/speech_commands_v0.02.tar.gz`，再运行 `python -m src.download_data`。

注意：这是十类英文指令闭集演示，不含静音/未知词拒识，不能直接用于真实家电控制。CNN softmax 概率未经校准，不能作为动作执行的安全保证。

## 方法摘要

1. **预处理**：单声道、16 kHz、预加重（系数 0.97）、补零或截断为 1 秒。
2. **时频分析**：波形、STFT 幅度谱、对数 Mel 谱、MFCC，见 `results/timefreq/`。
3. **SVM**：20 维 MFCC 及一阶、二阶差分，对时间轴统计均值、标准差、最大值、中位数（240 维）。`StandardScaler` 只在训练集拟合。在验证集上比较线性核与 RBF 核及不同 `C`，取验证准确率最高的一组。概率校准只使用验证集。
4. **小型 CNN**：输入为按句归一化的对数 Mel 谱（40×101）。结构为 3 层 Conv-BN-ReLU-MaxPool，全局平均池化后接一层 64 维全连接与 Dropout。训练时对频谱做不超过 ±8 帧（约 80 ms）的时间平移。按验证准确率早停并保存最优权重。
5. **评估**：独立测试集上报告总体准确率、宏平均 F1、逐类 precision / recall / F1 与混淆矩阵，见 `results/metrics/` 与 `results/figures/`。
6. **错误分析**：基于评估阶段保存的测试预测（不再重复推理调参），导出高频混淆对与典型误判的时频图，见 `results/errors/`。


## 本次运行得到的测试集结果（种子 42）

独立测试集共 4,074 条，仅评估一次：

| 模型 | 设置 | 准确率 | 宏平均 F1 |
| --- | --- | ---: | ---: |
| SVM | 线性核，C=10 | 0.7732 | 0.7726 |
| 小型 CNN | 3 层卷积 + GAP + FC | 0.9433 | 0.9433 |

CNN 验证集最佳准确率 0.9476。完整表格、混淆矩阵、训练曲线与错误案例见 `results/`，文字分析见 `reports/24001360412_周俊毅_智能家居语音指令识别.md`。

## 组员与待确认项

周俊毅（24001360412）、董佳宝（24001360409）。班级、实际分工、提交日期待组员填写，不虚构。`results/audit/listening_checklist_30.csv` 为每类三条真实样本及客观量，人工试听感受待成员实际试听后记录。模板填写 Word 草稿在 `reports/`。

## 主要目录

```
hw26_smart_home/
  README.md
  requirements.txt
  run_all.py
  run_demo.bat
  src/                 下载、划分、特征、训练、评估
  app/demo.py          自定义网页演示
  models/              训练好的 SVM / CNN 权重与训练日志
  results/             指标、混淆矩阵、训练曲线、时频图、错误案例
  reports/             实验报告草稿
  data/                下载数据、划分 CSV、特征缓存（需本地下载，不随作业提交整包数据）
```

## 参考与改动说明

允许使用的开源资源仅作为数据或工具，核心划分、特征、对照实验与训练流程为本次作业编写，没有整段搬运已有仓库。

| 来源 | 用途 | 说明 |
| --- | --- | --- |
| Speech Commands v0.02（Warden, 2018） | 公开语音数据与官方划分列表 | 只使用 10 类指令；增加说话人泄漏核对 |
| librosa / soundfile | 读音频、MFCC、Mel 谱与绘图 | 调用库函数，未复制示例工程 |
| scikit-learn | SVM、标准化、指标 | 超参数网格与训练流程自行设计 |
| PyTorch | 小型 CNN 实现与训练循环 | 网络结构为作业中设计的 3 层卷积，非预训练大模型 |
| FastAPI / 原生网页 | 演示界面 | 自行接入本项目的推理代码 |

## AI 使用声明

本项目在课程作业助手协助下完成工程实现与调试；代码及报告草稿由 AI 协助生成，实验设计、数据划分、训练与结果由本项目脚本复现。尚待学生独立阅读、复核和修改，不声称已独立完成。测试集未用于调参。若课程仅允许 AI 辅助调试、润色，本草稿尚不符合该范围，需依教师要求调整。
