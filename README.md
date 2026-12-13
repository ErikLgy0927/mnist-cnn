# MNIST 手写数字识别课程设计

两层 CNN 识别单张图片中的一个数字（0～9）。项目包含数据处理、训练与学习率对照、评估、Notebook 报告和 Tkinter 桌面应用。训练与推理使用 CPU，不需要独立显卡。

## 别人解压后怎样运行（Windows）

从 GitHub 克隆或下载源码 ZIP 时，仓库保留训练好的模型与报告，不包含 MNIST 数据集和 Python 环境。先按下述步骤安装环境，手写和打开图片可直接使用；要使用随机样图，可在项目终端执行 `.\.venv\Scripts\python.exe .\predict.py --index 0` 下载 MNIST 测试数据。完整重跑 Notebook 或 `train.py` 时会按需下载训练集和测试集。首次下载需要网络，已有完整缓存后可离线使用。

1. 完整解压文件夹，不要在压缩包预览中运行。
2. 安装64位 Python 3.12，保留 Python Launcher、pip 和 Tcl/Tk。运行 `py -3.12 --version` 确认可用。
3. 联网双击 `setup_cpu.cmd`。它在解压目录创建 `.venv`、安装依赖、检查导入，并在该环境内注册标准 `python3` 内核。看到 `Setup complete` 才表示安装完成。
4. 双击 `启动识别系统.cmd`。已有 `outputs/digit_cnn_inference.pt` 时不需要训练；保留启动控制台，关闭识别窗口后控制台自动退出。异常信息记录在 `.run/desktop.log`，启动失败会显示日志并等待按键。
5. 打开 Notebook 可使用 VS Code，或双击 `打开Notebook.cmd` 启动 JupyterLab；保留其控制台，按终端提示访问本机地址。

环境安装需要联网。模型和完整MNIST数据在包中时，识别软件可离线运行；缺少数据时“随机样图”会提示，手写和打开图片仍可使用。

## 在 VS Code 中运行

安装 VS Code 的 Python 与 Jupyter 扩展，打开整个解压文件夹，或打开 `MNIST_CNN.code-workspace`。

- 软件：执行“Python: Select Interpreter”，选择本项目 `.venv\Scripts\python.exe`，打开 `app.py` 并选择“Run Python File in Terminal”。
- Notebook：打开 `MNIST_CNN.ipynb`，右上角“选择内核 → Python环境”，选择本项目 `.venv\Scripts\python.exe`，再点击“全部运行”。
- 配置使用 `${workspaceFolder}` 相对定位，不依赖原电脑的盘符或用户名。VS Code 如果记住了其他解释器，需要手动重新选择；不要按内核名称猜测，应核对项目路径。

第4节会重新训练两个学习率配置，各5轮。只演示软件时直接启动应用，不必点击“全部运行”。

## 命令行预测

```powershell
.\.venv\Scripts\python.exe .\predict.py --index 0
.\.venv\Scripts\python.exe .\predict.py --image "你的单数字图片.png"
```

外部图片使用干净背景和单个完整数字。系统将其灰度化、统一背景极性、按笔画外接框裁剪、等比缩放并居中。Top3是softmax分数，不是经校准的正确概率；MNIST准确率不代表鼠标手写准确率。

详细步骤、结果核对和常见问题见 [复现教程](复现教程.md)。分享工程与课程提交要求分别处理；提交文件名及附件范围以老师的要求为准。
