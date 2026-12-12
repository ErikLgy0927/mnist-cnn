# %% [markdown]
# # 基于两层 CNN 的 MNIST 手写数字识别
# 机器学习综合设计 · 题目三 | 作者：黎广源、卢子豪、滕泰旭
#
# 本课设基于 MNIST 数据集，设计并实现了一套手写数字识别系统，完成从数据预处理、模型训练与调参到性能评估和交互预测的完整流程。识别对象是单张图片中的一个数字，共分为 0—9 十类。像素先归一化到 [0,1]。官方训练集划分为 54,000 张训练图和 6,000 张验证图，另将官方 10,000 张测试图保留到最终评估。
#
# 模型采用两层卷积神经网络。卷积和最大池化提取笔画特征，全连接层输出十个类别的分数。训练使用交叉熵损失和 Adam 优化器，对比两个学习率，根据验证集结果选择模型配置和训练轮次。随后计算测试准确率、各类精确率、召回率与 F1，并结合混淆矩阵、随机预测样例和错例分析评价模型表现。
#
# 应用部分实现了鼠标手写、本地图片和随机样图三种输入方式。外部图片经过灰度化、前景极性统一、笔画裁剪、等比缩放和居中后送入模型，界面展示实际输入、预测数字和前三类模型分数。Notebook 中保留完整训练评估过程、单图预测代码及桌面界面启动入口，支持对照代码讲解并现场演示。
#
#
# ## 讲解路线
#
# | 讲解顺序 | 主讲成员 | 展示位置 | 说明重点 |
# |---|---|---|---|
# | 1 | 滕泰旭 | [数据处理](#defense-data) | 单数字十分类任务；54,000张训练、6,000张验证、10,000张测试；像素归一化与数据探索 |
# | 2 | 滕泰旭 | [模型设计与框架图](#defense-model) | 两层卷积与最大池化；空间尺寸28→14→7；全连接层输出对应0～9的10类logits |
# | 3 | 卢子豪 | [训练与学习率对照](#defense-training) | Adam优化器；两个学习率各训练5轮；按验证准确率选模型，同分时比较验证损失 |
# | 4 | 卢子豪 | [测试评估](#defense-evaluation)与[错例分析](#defense-errors) | 测试准确率、逐类指标和宏平均F1；混淆矩阵；随机预测与典型误判 |
# | 5 | 黎广源 | [软件模块](#software-modules)、[predict.py](#software-predict)与[app.py](#software-app) | 两个文件的职责与调用关系；预测模块各函数的功能；核心软件方法按职责分类 |
# | 6 | 黎广源 | [界面与事件绑定](#software-events)、[识别流程](#software-flow)及[桌面演示](#software-launch) | 界面元素与按钮、鼠标事件绑定；第7.6节生成数字7并预测；启动GUI演示随机样图、图片和手写识别 |
# | 7 | 三人按负责内容说明，黎广源整合 | [总结](#defense-summary) | 实验结论、不足与改进、成员分工、参考资料及AI使用说明 
#
# ## 1. 运行环境与实验设置
# 本实验固定使用 CPU。两个配置使用相同的数据划分、随机种子、初始化、批次顺序和最大训练轮数，仅改变 Adam 的学习率。
# %%
import json
import math
import platform
import random
import time
from pathlib import Path

import matplotlib as mpl
import numpy as np
import sklearn
import torch
import torchvision
from IPython.display import Image as OutputImage, Markdown, display
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST

mpl.use('Agg')
import matplotlib.pyplot as plt

SEED = 42
BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATES = (0.001, 0.0003)  # first entry is the baseline
DATA = Path('data')
OUT = Path('outputs')
OUT.mkdir(exist_ok=True)
DEVICE = torch.device('cpu')
torch.set_num_threads(min(torch.get_num_threads(), 6))


def seed_training(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


seed_training(SEED)
environment = {
    'python': platform.python_version(),
    'torch': torch.__version__,
    'torchvision': torchvision.__version__,
    'scikit_learn': sklearn.__version__,
    'numpy': np.__version__,
    'matplotlib': mpl.__version__,
    'device': str(DEVICE).upper(),
    'cpu_threads': torch.get_num_threads(),
}
print(json.dumps(environment, indent=2))
mpl.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False})


def show_figure(fig, filename):
    path = OUT / filename
    fig.savefig(path, dpi=160, bbox_inches='tight', facecolor='white')
    display(OutputImage(filename=str(path)))
    plt.close(fig)
# %% [markdown]
# <a id="defense-data"></a>
#
# ## 2. 数据预处理与探索
# MNIST 原始图像为 `28×28` 像素的灰度图。把 `uint8` 像素除以 `255` 得到 `[0,1]` 范围的 `float32`，并增加单通道维度。在官方 60,000 张训练图内按类别分层划分 54,000 张训练图、6,000 张验证图。官方 10,000 张测试图不参与训练和选择。类别标签保持为 `0–9` 的整数。
# %%
official_train = MNIST(DATA, train=True, download=True)
train_idx, val_idx = train_test_split(
    np.arange(len(official_train)), test_size=6000,
    stratify=official_train.targets.numpy(), random_state=SEED,
)


def to_float_images(pixels):
    return pixels.unsqueeze(1).to(torch.float32).div_(255.0)


images = to_float_images(official_train.data)
labels = official_train.targets
train_data = TensorDataset(images[train_idx], labels[train_idx])
val_data = TensorDataset(images[val_idx], labels[val_idx])
print(f'Train: {len(train_data):,}; validation: {len(val_data):,}')
print(f'Train shape: {tuple(train_data.tensors[0].shape)}; pixel range: '
      f'[{images.min().item():.1f}, {images.max().item():.1f}]')

counts = torch.bincount(train_data.tensors[1], minlength=10).tolist()
display(Markdown('| 数字 | ' + ' | '.join(map(str, range(10))) + ' |\n|---|' +
                 '---:|' * 10 + '\n| 训练样本 | ' + ' | '.join(map(str, counts)) + ' |'))
fig, axes = plt.subplots(2, 5, figsize=(9, 4), layout='constrained')
fig.suptitle('Training examples: one image per digit', weight='bold')
for digit, ax in enumerate(axes.flat):
    sample = np.random.default_rng(SEED + digit).choice(train_idx[labels[train_idx].numpy() == digit])
    ax.imshow(images[sample, 0], cmap='gray', vmin=0, vmax=1)
    ax.set_title(str(digit))
    ax.axis('off')
show_figure(fig, 'training_samples.png')
# %% [markdown]
# 图中固定种子，按每类随机抽取一张训练图。相同类别可有不同的笔画风格，卷积能够利用图像中相邻像素组成的局部笔画，而不必首先把图像展开为一维输入。类别计数用于查看数据是否严重偏斜；后面仍用逐类指标检查较难识别的数字。
#
# <a id="defense-model"></a>
#
# ## 3. 模型设计与框架图
# 两个 `3×3` 卷积块逐步提取局部特征。卷积用 `padding=1` 保持高和宽，每次 `2×2` 最大池化将高和宽减半。网络最后输出 10 个原始分数（logits）；训练时交叉熵接收 logits 和整数标签，不在损失前手动加 softmax，预测取最大分数的下标。
# %%
class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(32 * 7 * 7, 10))

    def forward(self, x):
        return self.classifier(self.features(x))


preview_model = DigitCNN()
assert preview_model(torch.zeros(2, 1, 28, 28)).shape == (2, 10)
parameter_count = sum(p.numel() for p in preview_model.parameters())
print(preview_model)
print(f'Trainable parameters: {parameter_count:,}')

fig, ax = plt.subplots(figsize=(11.0, 2.15), layout='constrained')
ax.set(xlim=(0, 11), ylim=(0, 2))
ax.axis('off')
ax.set_title('Model architecture  |  dimensions exclude batch axis', loc='left', weight='bold', pad=6)
stages = [
    ('Input', '1 x 28 x 28'), ('Conv 16 + ReLU\nMaxPool 2 x 2', '16 x 14 x 14'),
    ('Conv 32 + ReLU\nMaxPool 2 x 2', '32 x 7 x 7'), ('Flatten + Linear', '1,568 to 10 logits'),
    ('Argmax', 'Digit 0 to 9'),
]
for i, (title, shape) in enumerate(stages):
    x = 0.22 + 2.14 * i
    ax.add_patch(FancyBboxPatch((x, 0.32), 1.91, 1.23, boxstyle='round,pad=0.05',
                                facecolor='#EBF5F1', edgecolor='#29785E', linewidth=1.2))
    ax.text(x + .955, 1.12, title, ha='center', va='center', fontsize=9, weight='bold', color='#123D33')
    ax.text(x + .955, .55, shape, ha='center', va='center', fontsize=8.8, color='#244A42')
    if i < len(stages) - 1:
        ax.annotate('', (x + 2.08, .93), (x + 1.97, .93), arrowprops={'arrowstyle': '->', 'color': '#38555F'})
show_figure(fig, 'model_architecture.png')
# %% [markdown]
# <a id="defense-training"></a>
#
# ## 4. 训练与学习率对照
# 这一节解决两件事：参数怎么算出来，以及为什么最后选了这个模型。
#
# ### 4.1 先看懂训练设置
#
# | 名称 | 本实验设置 | 可以怎样理解 |
# |---|---|---|
# | batch（批次） | 最多 128 张图 | 每看一批训练图，更新一次参数 |
# | epoch（轮次） | 每组 5 轮 | 完整遍历一次训练集叫一轮 |
# | loss（损失） | 交叉熵 | 衡量预测与真实标签的差距，是反向传播的依据 |
# | optimizer（优化器） | Adam | 根据梯度调整参数 |
# | learning rate（学习率） | 0.001、0.0003 | 控制参数更新的步幅；本实验只改变这一项 |
# | validation（验证） | 每轮训练后做一次 | 检查当前模型，选择配置和轮次，不更新参数 |
#
# 每轮有 `ceil(54000 / 128) = 422` 个训练批次，最后一批只有 112 张。
# 训练集用于学习参数；验证集用于选模型；第 5 节才使用测试集评价选定的模型。
# %%
def batches(dataset, shuffle=False):
    """把数据分批；训练时打乱，验证和测试时保持原顺序。"""
    # 每次创建独立且同种子的生成器，使两组学习率的训练批次顺序一致。
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(SEED))


# 输入是网络直接输出的 10 类分数（logits），标签是 0—9 的整数。
# CrossEntropyLoss 内部已包含 log-softmax，前面不再手动做 softmax。
criterion = nn.CrossEntropyLoss()
# %% [markdown]
# ### 4.2 一轮训练就是五个动作
#
# 顺序是：清空旧梯度 → 前向预测 → 算损失 → 反向求梯度 → 更新参数。
# 一个函数管训练和验证：传 optimizer 就训练，不传就只评估。
#
# `model.train(training)` 切模式，`torch.set_grad_enabled(training)` 决定记不记梯度。
# 这个网络没用 Dropout 和 BatchNorm，但写法上还是把训练和评估分开。
# `x` 的形状是 (这批几张,1,28,28)，`logits` 是 (这批几张,10)，`y` 是 (这批几张,)。
# %%
def run_epoch(model, loader, optimizer=None):
    """遍历一遍数据，返回按样本平均的损失和准确率。"""
    training = optimizer is not None
    model.train(training)  # True 为训练模式；False 等价于 model.eval()
    loss_sum = torch.zeros((), device=DEVICE)
    correct = torch.zeros((), dtype=torch.int64, device=DEVICE)
    seen = 0

    with torch.set_grad_enabled(training):
        for x, y in loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            if training:
                optimizer.zero_grad(set_to_none=True)  # ① 清空上一批的梯度

            logits = model(x)                         # ② 前向传播：得到 10 类分数
            loss = criterion(logits, y)                # ③ 对照真实标签计算交叉熵

            if training:
                loss.backward()                       # ④ 反向传播：计算各参数梯度
                optimizer.step()                      # ⑤ Adam 根据梯度更新参数

            batch_size = len(y)
            seen += batch_size
            # loss 是本批平均值，先乘本批张数，最后除以总张数。
            # 最后不足 128 张的小批次不会因此被赋予过大的权重。
            loss_sum += loss.detach() * batch_size
            batch_predictions = logits.detach().argmax(dim=1)
            correct += batch_predictions.eq(y).sum()

    return loss_sum.item() / seen, correct.item() / seen
# %% [markdown]
# **代码读法：**`argmax(dim=1)` 在每张图的 10 个分数中取最大值的下标，即预测数字；
# `eq(y).sum()` 统计本批预测正确的张数；`detach()` 让指标统计脱离计算图；`item()` 把单个张量值变成 Python 数值。
# 验证阶段仍计算预测和损失，但不执行清梯度、反向传播和参数更新。
#
# ### 4.3 每组练 5 轮，留下验证最好的一轮
#
# 挑最好的规则先定好：验证准确率优先，一样就比验证损失，再一样取先出现的。
# `val_score` 返回一对值，Python 从左到右比；损失加负号，这样损失越小分数越高。
# %%
def val_score(row):
    """只依据验证集选模型，不查看测试集结果。"""
    return row['val_acc'], -row['val_loss']


def train_config(lr):
    """训练一个学习率配置，返回逐轮记录、最佳记录和最佳权重。"""
    seed_training(SEED)  # 每组重新设种子，从相同的初始参数开始
    model = DigitCNN().to(DEVICE)  # 新模型，不沿用上一组的训练结果
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_loader = batches(train_data, shuffle=True)
    val_loader = batches(val_data)
    history = []       # 每轮的训练/验证损失和准确率
    best = None        # 当前最好的验证记录
    weights = None     # 对应那一轮的模型参数快照

    for epoch in range(1, EPOCHS + 1):
        started = time.perf_counter()
        train_loss, train_acc = run_epoch(model, train_loader, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader)  # 不传优化器，不更新参数
        row = dict(lr=lr, epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                   val_loss=val_loss, val_acc=val_acc)
        history.append(row)

        if best is None or val_score(row) > val_score(best):
            best = row
            # clone() 复制数值，避免后续训练把最佳轮次的参数一起改掉。
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(f'lr={lr:g} | epoch {epoch}/{EPOCHS} | train loss {train_loss:.4f} | '
              f'val acc {val_acc:.2%} | val loss {val_loss:.4f} | '
              f'{time.perf_counter() - started:.1f}s', flush=True)
    return history, best, weights
# %% [markdown]
# ### 4.4 公平比两个学习率，定下最终模型
#
# 两组只有学习率不同，网络、数据切分、初始参数、批次顺序、优化器和轮数都一样。
# 比的是同样 5 轮预算下谁更好，换个设置结论未必成立。
# 每组都练满 5 轮，再把最好的那轮权重找回来。没有提前停止，也没有学习率衰减。
#
# 这个单元会真的重新训练两组。答辩现场不用跑，看存好的表格和曲线就行。
# %%
runs = []  # 每项是 (history, best, weights)，顺序对应 LEARNING_RATES
for lr in LEARNING_RATES:
    runs.append(train_config(lr))

# 先在每组中选最佳轮次，再用同一验证规则在两组之间选择。
selected_index = max(range(len(runs)), key=lambda i: val_score(runs[i][1]))
history, selected, weights = runs[selected_index]
torch.save({'state_dict': weights, 'selected': selected}, OUT / 'best_cnn.pt')
# %%
rows = ['| 配置 | 学习率 | 最佳轮次 | 验证准确率 | 验证损失 |', '|---|---:|---:|---:|---:|']
for i, (_, best, _) in enumerate(runs):
    label = ('基线' if i == 0 else '备选') + ('（选中）' if i == selected_index else '')
    rows.append(f'| {label} | {best["lr"]:g} | {best["epoch"]} | {best["val_acc"]:.2%} | {best["val_loss"]:.4f} |')
display(Markdown('\n'.join(rows)))

base = runs[0][1]
delta = (selected['val_acc'] - base['val_acc']) * 100
choice = (f'备选配置在验证集上按预定规则胜出，准确率变化 {delta:+.2f} 个百分点。'
          if selected_index else '备选配置没有超过基线，保留基线。')
display(Markdown(f'**结论：**{choice} 这只是一次固定种子的对比，不判断差异显不显著。'))
# %% [markdown]
# ### 4.5 用曲线看收敛，定轮次
#
# 四个小图：左上训练损失、右上验证损失、左下验证准确率，虚线标出选中的轮次。
# 右下对照所选配置的训练/验证准确率。训练准确率是本轮各批次更新前预测的累计值，
# 验证准确率是该轮结束后固定模型的结果，因此不能机械地要求训练值一定高于验证值。
#
# 讲的时候先看趋势再说选择：如果训练损失还在降、验证损失却抬头了，说明继续练下去未必更好。一次小波动先别急着说过拟合。
# %%
fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
fig.suptitle('Learning-rate comparison', weight='bold')
colors = ['#147B68', '#B76317']
for i, (run, _, _) in enumerate(runs):
    ep = [r['epoch'] for r in run]
    label = f'LR {run[0]["lr"]:g}'
    axes[0, 0].plot(ep, [r['train_loss'] for r in run], 'o-', color=colors[i], label=label)
    axes[0, 1].plot(ep, [r['val_loss'] for r in run], 'o-', color=colors[i], label=label)
    axes[1, 0].plot(ep, [r['val_acc'] * 100 for r in run], 'o-', color=colors[i], label=label)

ep = [r['epoch'] for r in history]
axes[1, 1].plot(ep, [r['train_acc'] * 100 for r in history], 'o-', label='Train', color=colors[0])
axes[1, 1].plot(ep, [r['val_acc'] * 100 for r in history], 's--', label='Validation', color=colors[1])
axes[1, 0].axvline(selected['epoch'], color='#777777', linestyle='--', label='Selected epoch')
axes[0, 0].set(title='Training loss', ylabel='Cross-entropy loss', ylim=(0, None))
axes[0, 1].set(title='Validation loss', ylabel='Cross-entropy loss', ylim=(0, None))
axes[1, 0].set(title='Validation accuracy', ylabel='Accuracy (%)')
axes[1, 1].set(title=f'Selected run (LR {selected["lr"]:g})', ylabel='Accuracy (%)')
for ax in axes.flat:
    ax.set(xlabel='Epoch', xticks=ep)
    ax.grid(axis='y', alpha=.24)
    ax.legend(frameon=False)
show_figure(fig, 'learning_curves.png')
# %% [markdown]
# <a id="defense-evaluation"></a>
#
# ## 5. 独立测试集性能评估
# 模型选好了，用从没参与训练和调参的测试图看看它到底行不行。
#
# ### 5.1 读入最佳权重，预测测试集
#
# 用的是第 4 节存下来的最佳一轮，不是训练结束时的最后一轮。
# `eval()` 切到评估模式，`inference_mode()` 关掉梯度记录省开销；测试阶段不更新参数。
# 测试集不打乱，预测结果第 i 项就对应原测试图第 i 张，方便回查。
# %%
official_test = MNIST(DATA, train=False, download=True)
test_images = to_float_images(official_test.data)
truth = official_test.targets.numpy()
test_data = TensorDataset(test_images, official_test.targets)

checkpoint = torch.load(OUT / 'best_cnn.pt', map_location='cpu', weights_only=True)
weights = checkpoint['state_dict']
model = DigitCNN().to(DEVICE)
model.load_state_dict(weights)
model.eval()

# 为第 7 节导出同一组权重；界面加载它，不需要重新训练。
export_model = DigitCNN().eval()
export_model.load_state_dict(weights)
torch.jit.trace(export_model, torch.zeros(1, 1, 28, 28)).save(str(OUT / 'digit_cnn_inference.pt'))

scores = []  # 保存每张图对 10 个类别的 softmax 分数
with torch.inference_mode():
    for x, _ in batches(test_data):
        scores.append(model(x.to(DEVICE)).softmax(dim=1).cpu())
probabilities = torch.cat(scores).numpy()  # (10000, 10)
predicted = probabilities.argmax(axis=1)  # (10000,)，每张图的预测数字
# %% [markdown]
# ### 5.2 准确率、精确率、召回率和 F1
#
# 拿数字 9 举例：TP 是真是 9 也认成 9，FP 是别的数字被认成 9，FN 是真是 9 却认成别的。
#
# | 指标 | 计算方法 | 回答的问题 |
# |---|---|---|
# | 准确率 Accuracy | 全部正确张数 / 全部测试张数 | 整体有多少认对了？ |
# | 精确率 Precision | TP / (TP + FP) | 预测为这个数字的图片中，有多少是真的？ |
# | 召回率 Recall | TP / (TP + FN) | 真实属于这个数字的图片中，有多少被找对了？ |
# | F1 | 2 × Precision × Recall / (Precision + Recall) | 精确率和召回率的综合表现怎样？ |
# | 宏平均 F1 | 10 个类别 F1 的算术平均 | 每个数字同等重要时表现怎样？ |
#
# 各类先算 F1 再平均得到宏 F1。分数用 softmax 显示，其实直接对 logits 取最大值，预测结果一样。
# %%
digits = list(range(10))
matrix = confusion_matrix(truth, predicted, labels=digits)
metrics = classification_report(truth, predicted, labels=digits, output_dict=True, zero_division=0)
accuracy = float(np.mean(truth == predicted))
correct = int(np.trace(matrix))  # 混淆矩阵对角线之和，就是正确张数
print(f'Test accuracy: {accuracy:.2%} ({correct:,}/{len(truth):,}); macro F1: {metrics["macro avg"]["f1-score"]:.4f}')
print(f'Misclassified: {len(truth) - correct:,} / {len(truth):,}')
rows = ['| 数字 | 精确率 | 召回率 | F1 | 样本量 |', '|---|---:|---:|---:|---:|']
for name in [*map(str, digits), 'macro avg']:
    item = metrics[name]
    rows.append(f'| {name} | {item["precision"]:.2%} | {item["recall"]:.2%} | {item["f1-score"]:.4f} | {item["support"]:.0f} |')
display(Markdown('\n'.join(rows)))
# %% [markdown]
# ### 5.3 混淆矩阵：读出模型容易把谁认成谁
#
# 竖着是真实数字，横着是预测数字。对角线认对了，其余是认错了。
# 第 9 行第 4 列就是“真是 9 却认成 4”，和“真是 4 认成 9”分开数。
# 格子里是张数，颜色深浅是这一行里的占比。
# %%
matrix_pct = matrix / matrix.sum(axis=1, keepdims=True) * 100
fig, ax = plt.subplots(figsize=(8.05, 6.4), layout='constrained')
heat = ax.imshow(matrix_pct, cmap='Blues', vmin=0, vmax=100)
ax.set(title='MNIST test confusion matrix | Cell labels are counts', xlabel='Predicted digit',
       ylabel='True digit', xticks=digits, yticks=digits)
fig.colorbar(heat, ax=ax, shrink=.86, label='Share of true digit (%)')
for true in digits:
    for pred in digits:
        ax.text(pred, true, str(matrix[true, pred]), ha='center', va='center', fontsize=8.7,
                color='white' if matrix_pct[true, pred] >= 62 else '#172B3A')
show_figure(fig, 'confusion_matrix.png')
# %%
# 去掉正确分类，只对错误方向排序。样本数多的方向排在前面。
off_diag = matrix.copy()
np.fill_diagonal(off_diag, 0)
pairs = sorted(((int(off_diag[a, b]), a, b) for a in digits for b in digits if off_diag[a, b]),
               key=lambda pair: (-pair[0], pair[1], pair[2]))
weakest = min(digits, key=lambda digit: metrics[str(digit)]['recall'])
common = '；'.join(f'真值 {a} → 预测 {b}（{n} 张）' for n, a, b in pairs[:3]) or '无误判'
display(Markdown(f'**读图：**错得最多的是 {common}。'
                 f'召回率最低的是 {weakest}（{metrics[str(weakest)]["recall"]:.2%}）。'
                 '矩阵能看出常在哪儿出错，但为什么错还得看具体的图。'))
# %% [markdown]
# <a id="defense-errors"></a>
#
# ## 6. 随机预测与典型误判
# 指标是一堆数字，这一节把对应的图翻出来看看，错误到底长什么样。
#
# ### 6.1 先随机抽，不专门挑对的
#
# 从 1 万张测试图里随机抽 12 张，事先不看对错，固定种子保证每次抽到同一批。
# 12 张只是看个样子，准确率还是按上一节 1 万张算。
# %%
def plot_predictions(indices, title, filename, max_cols):
    """按测试集编号展示图片、真值和预测；编号用于回查原图。"""
    cols = min(max_cols, len(indices))
    rows = math.ceil(len(indices) / cols)
    fig, axs = plt.subplots(rows, cols, squeeze=False, figsize=(cols * 1.57, rows * 1.65 + .3),
                            layout='constrained')
    fig.suptitle(title, weight='bold')
    for ax in axs.flat:
        ax.axis('off')
    for ax, idx in zip(axs.flat, indices):
        ax.imshow(test_images[idx, 0], cmap='gray', vmin=0, vmax=1)
        ok = truth[idx] == predicted[idx]
        ax.set_title(f'True {truth[idx]} | Pred {predicted[idx]}\n#{idx} · {"OK" if ok else "Error"}',
                     fontsize=8.8, color='#284155' if ok else '#9B301E')
    show_figure(fig, filename)


rng = np.random.default_rng(SEED)
random_ids = rng.choice(len(truth), size=12, replace=False)
plot_predictions(random_ids, 'Random test examples | n = 12', 'random_predictions.png', 6)
# %% [markdown]
# ### 6.2 再看错得最多的几种
#
# 从混淆矩阵里挑错得最多的三个方向，每个方向随机选最多三张。
# 这些图是专门挑出来研究错误的，不能拿来算整体错误率。
# 表格留了测试编号、真值、预测和分数，可以一张张对。
# %%
error_ids = []
for n, a, b in pairs[:3]:
    eligible = np.flatnonzero((truth == a) & (predicted == b))
    error_ids.extend(rng.choice(eligible, size=min(3, n), replace=False).tolist())
if error_ids:
    plot_predictions(error_ids, 'Examples from frequent confusion pairs', 'misclassifications.png', 3)
    rows = ['| 测试集编号 | 真实数字 | 预测数字 | 预测类别分数 | 真实类别分数 |',
            '|---:|---:|---:|---:|---:|']
    for idx in error_ids:
        true_digit = int(truth[idx])
        predicted_digit = int(predicted[idx])
        rows.append(f'| {idx} | {true_digit} | {predicted_digit} | '
                    f'{probabilities[idx, predicted_digit]:.2%} | {probabilities[idx, true_digit]:.2%} |')
    display(Markdown('\n'.join(rows)))
else:
    display(Markdown('本次测试没有错例。'))
# %% [markdown]
# ### 6.3 答辩时怎么讲一张错图
#
# 1. 先讲事实：编号、真值、预测值，再到混淆矩阵里看这个方向错了多少次。
# 2. 再讲看到的现象：开口、横画、连笔、交叉这些地方像不像别的数字。只能说“看起来像”，一张图证明不了网络内部怎么想。
# 3. 最后讲改进：可以给训练集加一点平移或旋转，用验证集重新比。这是后续想法，这次没做。
#
# 分数再高也可能认错，softmax 的百分数不等于正确概率。
# 这些结论只针对这次固定种子、两个学习率、各 5 轮的 MNIST 实验，不代表手机拍照或鼠标手写的表现。
#
# ### 6.4 把数字存下来，方便核对
#
# `metrics.json` 存环境、设置、每轮记录和汇总指标，`test_predictions.npz` 存每张图的真值、预测和分数。
# 答辩说的数字都能从这两个文件里查到，不用背。
# %%
report = {
    'seed': SEED, 'batch_size': BATCH_SIZE, 'epochs': EPOCHS, 'parameters': parameter_count,
    'train_size': len(train_data), 'validation_size': len(val_data), 'test_size': len(test_data),
    'environment': environment, 'selected': selected, 'test_correct': correct, 'test_accuracy': accuracy,
    'test_macro_f1': metrics['macro avg']['f1-score'], 'classification_report': metrics,
    'confusion_matrix': matrix.tolist(), 'histories': [run for run, _, _ in runs],
    'random_examples': random_ids.tolist(), 'error_examples': error_ids,
}
(OUT / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
np.savez_compressed(OUT / 'test_predictions.npz', true=truth, predicted=predicted, scores=probabilities)
# %% [markdown]
# <a id="defense-demo"></a>
#
# ## 7. 软件结构、函数分工与现场演示
#
# 本节说明训练好的 CNN 如何用于桌面识别。软件支持使用鼠标手写、本地图片和MNIST取随机样图三种输入方式，显示实际模型输入、预测数字、最高的三类模型分数及运行状态。模型来自前面实验导出的 `outputs/digit_cnn_inference.pt`，这个文件是训练好的TorchScript格式的CNN推理模型，里面保存了网络的计算结构和训练得到的参数。界面运行时加载已有权重进行推理。
#
#  [模块关系](#software-modules) → [predict.py 函数](#software-predict) → [app.py 函数分类](#software-app) → [界面与事件绑定](#software-events) → [一条识别流程](#software-flow) → [启动与演示](#software-launch)。
# <a id="software-modules"></a>
#
# ### 7.1 模块功能与关系
#
# | 文件或对象 | 职责 | 与其他部分的关系 |
# |---|---|---|
# | `predict.py` | 提供读图、灰度处理、预处理、模型加载、分类和样图读取函数 | `app.py` 导入并调用其中的函数；也支持独立命令行预测 |
# | `app.py` 中的 `DigitApp` | 保存软件状态，注册界面、输入操作和识别展示 | 接收用户事件，调用预测模块，再更新Tkinter控件 |
# | `app.py` 中的 `main()` | 创建窗口、设置样式、创建应用对象并进入事件循环 | 是桌面应用的启动入口 |
# | `outputs/digit_cnn_inference.pt` | 保存已经训练好的TorchScript模型 | 由 `load_model()` 载入，由 `classify()` 调用 |
#
# `predict.py` 的7个函数均定义在模块顶层，没有封装成类；`app.py` 的核心是 `DigitApp` 类，其方法通过 `self` 读写同一个应用对象的状态。
#
# ```python
# # app.py 使用的模块接口
# from predict import (
#     MODEL_FILE, open_image, grayscale_image, preprocess,
#     load_model, classify, mnist_examples,
# )
# ```
#
# 主要流程是：用户操作 → `DigitApp` 的事件处理方法 → `predict.py` 的处理或分类函数 → `DigitApp` 更新界面。软件启动时把模型读进内存，后面每次识别都复用 `self.model`这个已经加载好的模型。
# %% [markdown]
# <a id="software-predict"></a>
#
# ### 7.2 predict.py：顶层函数及处理逻辑
#
# | 分类 | 函数 | 输入 → 输出 | 核心逻辑 |
# |---|---|---|---|
# | 图片读取 | `open_image(path)` | 文件路径 → Pillow 图片 | 打开文件，检查像素总量，按 EXIF 修正方向后返回图片 |
# | 灰度与透明背景 | `grayscale_image(image)` | Pillow 图片 → `L` 模式灰度图 | 普通图直接转灰度；透明图根据可见区域选择背景，再进行alpha合成 |
# | 外部输入规格化 | `preprocess(image)` | 外部图或手写画布 → `28×28` 灰度图 | 统一前景极性，裁剪笔画外接框，等比缩放，在黑底画布居中 |
# | 模型加载 | `load_model(path=MODEL_FILE)` | 模型路径 → CPU 上的模型 | 加载 TorchScript，切换 `eval()`；用缓存复用相同调用的结果 |
# | 分类推理 | `classify(image, model)` | 标准灰度图与模型 → Top3 列表 | 检查输入，转张量并归一化，前向推理，softmax 后取前三类 |
# | 样图读取 | `mnist_examples(download=False)` | 下载开关 → MNIST 测试集对象 | 使用项目 `data/`，`train=False`，缓存数据集对象 |
#
# <details>
# <summary>展开：6个函数</summary>
#
# **1. `open_image(path)`：读取文件。** 使用 `with Image.open(path)` 管理文件句柄。若宽×高超过16,000,000，抛出 `ValueError`；随后通过 `ImageOps.exif_transpose()` 修正照片方向，返回图片。`app.py` 的 `load_path()` 调用并捕获读图异常。
#
# **2. `grayscale_image(image)`：灰度化并处理透明区域。** 没有alpha或透明信息时直接 `convert('L')`。有透明信息时转为RGBA，取得灰度和alpha通道，用 `alpha≥128` 找到较不透明区域，根据这些区域的灰度中位数选择黑色或白色背景，最后按alpha合成。返回无透明通道的灰度图。
#
# **3. `preprocess(image)`：将外部输入规格化。** 顺序如下：
#
# 1. 调用 `grayscale_image()`；若最大灰度与最小灰度之差小于15，拒绝没有明显笔画的低对比度图片。
# 2. 用 `autocontrast()` 拉伸对比度，取图片边缘像素的中位数判断背景；边缘中位数大于127时反色，统一为暗底亮笔画。
# 3. 用灰度大于50的掩膜查找外接框；没有外接框则拒绝。这个阈值用于找范围，实际缩放的笔画仍来自灰度图。
# 4. 裁出笔画；若其最长边小于 `max(2, round(原图最短边×0.09))`，拒绝过小输入。
# 5. 令缩放比例为 `20 / 笔画最长边`，用LANCZOS等比缩放，保持宽高比例。
# 6. 创建 `28×28` 黑底画布，按缩放后图片的外接框居中粘贴，返回 `L` 模式图片。
#
# **4. `load_model(path=MODEL_FILE)`：读取部署模型。** `MODEL_FILE` 基于 `predict.py` 所在目录定位 `outputs/digit_cnn_inference.pt`。`torch.jit.load(..., map_location='cpu')` 将模型加载到 CPU，`.eval()` 设置评估模式。
#
# **5. `classify(image, model)`：把标准图片变成预测。** 先检查模式为 `L` 且尺寸为 `(28,28)`，否则抛出 `ValueError`。将像素转为 float32，加入批次和通道维度并除以255，得到 `(1,1,28,28)`。沿类别维度执行softmax和 `topk(3)`。返回 `[(数字, 分数), ...]`，按分数从高到低排列。Top3分数是10类softmax中选出的三项。
#
# **6. `mnist_examples(download=False)`：提供标准样图。** 返回 `MNIST(ROOT / 'data', train=False, download=download)`，即测试集对象。GUI 默认只读取本地数据；命令行入口显式传入 `download=True`。缓存最多保留两种参数调用的结果。数据集返回图片和真实标签，真实标签仅供界面核对。
#
# </details>
# %% [markdown]
# <a id="software-app"></a>
#
# ### 7.3 app.py：核心软件代码
#
# `app.py` 用Tkinter实现事件驱动界面。程序进入 `mainloop()` 后等待操作，按钮点击或鼠标事件触发对应回调。`DigitApp` 共20个方法，按下面六类归纳。
#
# | 类别 | 方法或顶层函数 | 实现的功能与逻辑 |
# |---|---|---|
# | 启动与初始化 | 顶层 `main()`；`__init__()`、`init_model()` | 创建窗口与样式，初始化状态，创建控件，加载模型，启用识别按钮 |
# | 界面构建与刷新 | 顶层 `text()`；`build_ui()`、`render_pad()`、`reset_result()` | 统一创建标签，构建布局，刷新输入显示，清除旧预测与分数 |
# | 输入来源管理 | `set_source()`、`use_drawing()`、`choose_image()`、`load_path()`、`show_example()` | 记录当前来源，切换手写，选择文件，加载图片，读取随机标准样图 |
# | 手写绘制与编辑 | `point()`、`start_stroke()`、`move_stroke()`、`end_stroke()`、`draw_segment()`、`undo()`、`clear()` | 限制鼠标坐标，管理一笔的开始/移动/结束，写入图像，按历史快照撤销或清空 |
# | 状态与工具控制 | `set_status()`、`sync_tools()` | 更新底部提示，按输入模式和撤销栈状态启用或禁用工具 |
# | 识别与结果展示 | `recognize()` | 根据来源准备输入，调用 `classify()`，显示输入预览、数字、Top3和状态 |
#
# 初始化涉及两种内容：一是界面控件，二是应用状态。主要状态包括 `self.model`、`self.source`、`self.source_image`、`self.drawing`、`self.truth`、`self.stroke` 和 `self.undo_stack`。多个方法操作同一组状态，因此把它们封装进 `DigitApp` 类。
#
# <details>
# <summary>展开：各类函数的具体逻辑与调用关系</summary>
#
# **启动与初始化。** `main()` 创建 `tk.Tk()`，设置`clam`主题、按钮和进度条样式，实例化 `DigitApp(root)`，最后执行 `root.mainloop()`。`__init__()` 初始化白底320×320灰度画板、输入来源、模型变量、笔宽与撤销栈，设置窗口大小，然后依次调用 `build_ui()`、`reset_result()`、`set_source()` 和 `render_pad()`。它用 `root.after_idle(self.init_model)` 将模型加载安排在事件循环空闲时执行。`init_model()` 限制 PyTorch 使用2个CPU线程，调用 `load_model()`。
#
# **界面构建与刷新。** 顶层 `text()` 封装 `tk.Label`，统一字体、颜色和字号。`build_ui()` 创建左右分栏、输入画布、操作按钮、笔宽滑块、输入预览、预测数字、真实标签、3行分数与进度条、底部状态栏，并注册事件。`render_pad()` 只更新左侧显示：手写时显示 `self.drawing`，文件和样图按比例缩放到显示区域；MNIST 显示放大使用最近邻，其他图片使用 LANCZOS。显示图不替代原始输入。`reset_result()` 清除右侧输入预览、预测数字与Top3，保留当前输入来源和真实标签。`self.pad_photo`、`self.preview_photo` 保存 `PhotoImage` 引用，避免图片对象被回收后界面失去显示。
#
# **输入来源管理。** `set_source()`同时更新来源字符串、图片对象与真实标签，设置鼠标光标和来源提示，再调用 `sync_tools()`。`use_drawing()` 切回原有手写画板，刷新显示并清除旧结果；它本身不会清空笔迹。`choose_image()` 弹出文件选择框，用户选中后交给 `load_path()`。`load_path()` 调用 `open_image()`，捕获文件或图片异常，更新文件来源、刷新画面并自动调用 `recognize()`。`show_example()` 从本地MNIST测试集随机取一张图片及标签，避免与上一张索引相同，更新来源后自动识别；数据读取失败时在状态栏提示。
#
# **手写绘制与编辑。** 静态方法 `point(event)`将画布事件坐标减1并限制在0～319。`start_stroke()` 只在手写模式响应，保存一份落笔前的画布快照，最多保留32份，然后记录起点、绘制起始点、清除旧预测并显示“待识别”。`move_stroke()`在已有起点时，连接上一个点与当前位置并更新起点。`end_stroke()`将 `self.stroke`置为 `None`，结束该笔。`draw_segment()`用 Pillow 的 `ImageDraw`在 `self.drawing`上画线，并在端点补圆点，再刷新画板。真正供模型使用的是这张Pillow图片，不是从窗口截图获取笔迹。
#
# `undo()` 从撤销栈取出最近一张快照恢复画布，再调用 `use_drawing()`刷新；一次快照对应一次鼠标落笔。`clear()`新建空白画布并清空撤销栈，再刷新；按当前实现，清空后不能通过“撤销”恢复清空前的图。
#
# **状态与工具控制。** `set_status(value, error=False)` 更新底部文字，错误时用不同颜色。`sync_tools()` 只在手写模式启用笔宽滑块，且只有手写模式下撤销栈非空时才启用撤销和清空按钮。
#
# **识别与结果展示。** `recognize()` 先清除旧结果并检查模型是否已载入，再按来源准备输入。MNIST样图直接使用原始28×28灰度图；手写和文件调用 `preprocess()`。随后调用 `classify(model_input, self.model)`，捕获无效输入的 `ValueError`并提示。成功时把实际输入放大到140×140用于预览，显示Top1数字，逐行填写Top3及百分比进度条。
#
# </details>
# %% [markdown]
# <a id="software-events"></a>
#
# ### 7.4 初始化界面：有哪些元素，绑定了哪些操作
#
# 界面分为四个区域：顶部标题与模型状态；左侧输入区；右侧结果区；底部来源与运行提示。`pack()` 安排区域内部控件，`grid()` 安排主体左右分栏。结果区的模型输入预览展示真正送入 CNN 的图像，便于检查裁剪和居中效果。
#
# | 区域或控件 | 显示或用途 | 注册的回调或绑定 |
# |---|---|---|
# | 手写按钮 | 切回手写输入 | `command=self.use_drawing` |
# | 打开图片按钮 | 弹出选择框，读取并自动识别 | `command=self.choose_image` → `load_path()` |
# | 随机样图按钮 | 抽取 MNIST 测试图并自动识别 | `command=self.show_example` |
# | 输入画布 | 显示320×320输入区域，接收手写事件 | 按下 `<ButtonPress-1>` → `start_stroke`；拖动 `<B1-Motion>` → `move_stroke`；松开 `<ButtonRelease-1>` → `end_stroke` |
# | 撤销、清空按钮 | 编辑手写画布 | `command=self.undo`、`command=self.clear` |
# | 笔宽滑块 | 在9～29之间调整笔宽 | `variable=self.brush_width` 绑定 `IntVar`；`draw_segment()` 用 `.get()` 读取 |
# | 识别数字按钮 | 执行当前输入的分类 | `command=self.recognize`；模型加载成功后启用 |
# | 模型输入预览、预测数字、真实标签 | 显示处理后的输入和预测对照 | `recognize()`、`set_source()` 更新，没有点击回调 |
# | Top3标签与进度条 | 显示前三类模型分数 | `recognize()` 写入标签和进度条数值；`reset_result()` 清除 |
# | 来源和状态栏 | 显示输入来源、就绪或错误提示 | `set_source()`、`set_status()` 更新 |
#
# ```python
# # 按钮回调：传入函数本身，点击时由 Tkinter 调用。
# ttk.Button(actions, text='打开图片', command=self.choose_image)
#
# # 鼠标事件：回调接收 event，使用其中的坐标。
# self.pad.bind('<ButtonPress-1>', self.start_stroke)
# self.pad.bind('<B1-Motion>', self.move_stroke)
# self.pad.bind('<ButtonRelease-1>', self.end_stroke)
# ```
#
# `command=self.choose_image` 没有括号，表示注册回调；若写成 `command=self.choose_image()`，会在创建按钮时立即调用。`bind()` 注册的回调接收 `event`，而这里按钮的 `command` 不自动传入鼠标事件对象。笔宽使用变量绑定，代码没有给滑块单独注册 `command`。
# %% [markdown]
# <a id="software-flow"></a>
#
# ### 7.5 沿一次操作解释软件如何协作
#
# | 场景 | 调用顺序 | 输入处理与结果 |
# |---|---|---|
# | 手写识别 | `start_stroke` → 多次 `move_stroke` → `end_stroke`；点击识别后进入 `recognize` → `preprocess` → `classify` | 笔迹保存在 `self.drawing`，外接框裁剪、等比缩放和居中后分类；松开鼠标只结束笔画，不会自动识别 |
# | 本地图片 | `choose_image` → `load_path` → `open_image` → `set_source` / `render_pad` → `recognize` → `preprocess` → `classify` | 读入文件后自动识别，显示实际28×28输入与Top3 |
# | MNIST随机样图 | `show_example` → `mnist_examples` → `set_source` / `render_pad` → `recognize` → `classify` | 使用数据集原始28×28图，不再次执行外部图片裁剪；真实标签仅用于结果核对 |
#
# 下面摘出 `recognize()` 的关键分支。完整异常处理和界面更新见 `app.py`；这里作为讲解代码展示，不重复定义应用类。
#
# ```python
# if self.source == 'mnist':
#     model_input = self.source_image
# else:
#     image = self.drawing if self.source == 'draw' else self.source_image
#     model_input = preprocess(image)
#
# result = classify(model_input, self.model)
# prediction = result[0][0]
# ```
#
# 模型的输入张量为 `(1,1,28,28)`，依次对应输入张数、灰度通道、高、宽；输出为10类logits分数。`classify()` 通过softmax和 `topk(3)` 给出前三类，`recognize()` 将第一项也就是概率最高的一项显示为预测的数字。
# %% [markdown]
# ### 7.6 外部图片预处理与单图预测演示
#
# 下面完整保留 `open_image()`、`grayscale_image()`、`preprocess()` 和 `classify()` 的可执行实现，与 `predict.py` 对应函数的计算逻辑一致。代码可在Notebook内独立展示图片处理和模型推理。
#
# `predict_external_image()` 是本 Notebook 的演示包装函数，不是 `predict.py` 的顶层函数。它组合读图、预处理、TorchScript加载与分类，并返回实际输入和Top3；GUI 则由 `init_model()` 加载模型，由 `recognize()` 组织识别。外部图片应为背景干净的单个完整数字。
#
# 运行下面这一个代码单元格，会依次定义处理函数、生成数字7的PNG、加载模型并预测，打印预测数字与Top3，再显示原图和实际28×28输入。示例图片由程序绘制，不计入测试集准确率。
# %%
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageOps

MAX_IMAGE_PIXELS = 16_000_000


def open_image(path):
    """Read an image without keeping the file open after returning."""
    with Image.open(path) as img:
        if img.width * img.height > MAX_IMAGE_PIXELS:
            raise ValueError('图片过大，请先缩小到 1600 万像素以内。')
        return ImageOps.exif_transpose(img)

def grayscale_image(image):
    if 'A' not in image.getbands() and 'transparency' not in image.info:
        return image.convert('L')
    rgba = image.convert('RGBA')
    gray = rgba.convert('L')
    alpha = rgba.getchannel('A')
    opaque = np.asarray(alpha) >= 128
    visible = np.asarray(gray)[opaque]
    background = 0 if visible.size and np.median(visible) > 127 else 255
    return Image.composite(gray, Image.new('L', rgba.size, background), alpha)

def preprocess(image):
    """Convert a single digit to light ink on a dark 28x28 canvas."""
    grayscale = grayscale_image(image)
    low, high = grayscale.getextrema()
    if high - low < 15:
        raise ValueError('没有找到清晰笔画。请写入一个数字，或换一张对比度更高的图片。')
    grayscale = ImageOps.autocontrast(grayscale)
    pixels = np.asarray(grayscale)
    border = np.concatenate((pixels[0], pixels[-1], pixels[1:-1, 0], pixels[1:-1, -1]))
    if np.median(border) > 127:
        grayscale = ImageOps.invert(grayscale)
    bounds = grayscale.point(lambda value: 255 if value > 50 else 0).getbbox()
    if not bounds:
        raise ValueError('没有找到数字笔画。')
    digit = grayscale.crop(bounds)
    if max(digit.size) < max(2, round(min(grayscale.size) * 0.09)):
        raise ValueError('笔画太小，请写大一些或裁掉图片里多余的留白。')
    scale = 20 / max(digit.size)
    digit = digit.resize(tuple(max(1, round(side * scale)) for side in digit.size), Image.Resampling.LANCZOS)
    canvas = Image.new('L', (28, 28))
    canvas.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))
    return canvas

def classify(image, model):
    """Return three (digit, score) pairs from the exact 28x28 model input."""
    if image.mode != 'L' or image.size != (28, 28):
        raise ValueError('CNN 输入必须是 28×28 灰度图。')
    x = torch.from_numpy(np.array(image, dtype=np.float32))[None, None].div_(255)
    with torch.inference_mode():
        probs, digits = model(x).softmax(1).topk(3)
    return list(zip(digits[0].tolist(), probs[0].tolist()))


def predict_external_image(image_path, model_path=None):
    """读取一张外部单数字图片，返回实际输入和前三类模型分数。"""
    image_path = Path(image_path)
    model_path = Path('outputs/digit_cnn_inference.pt') if model_path is None else Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError('未找到模型权重，请先运行前面的训练与评估单元，或保留项目 outputs 文件夹。')
    model_input = preprocess(open_image(image_path))
    #把前面获取到的相对路径转换绝对路径以评估模式加载到CPU
    inference_model = torch.jit.load(str(model_path.resolve()), map_location='cpu').eval()
    result = classify(model_input, inference_model)

    top_digit, top_score = result[0]
    print(f"图片：{image_path.name} | 最高预测数字：{top_digit}，模型分数：{top_score:.2%}")
    print("Top3 预测：" + " | ".join(f"{d}: {s:.2%}" for d, s in result))

    return model_input, result

# ===== 生成示例图片，执行预测并显示结果 =====
from PIL import ImageDraw
from IPython.display import display, Markdown, Image as NotebookImage
from io import BytesIO
import matplotlib.pyplot as plt

# 本例是程序绘制的数字 7，只演示外部 PNG 的识别流程，不计入测试准确率。
demo_dir = Path('outputs')
demo_dir.mkdir(exist_ok=True)
demo_image = Image.new('L', (320, 320), 255)
ImageDraw.Draw(demo_image).line([(78, 73), (241, 73), (134, 265)], fill=20, width=19, joint='curve')
demo_file = demo_dir / 'defense_demo_7.png'
demo_image.save(demo_file)

input_file = demo_file
actual_input, result = predict_external_image(input_file)
fig, axes = plt.subplots(1, 2, figsize=(6, 3), layout='constrained')
axes[0].imshow(open_image(input_file), cmap='gray', vmin=0, vmax=255)
axes[0].set(title='External PNG', xlabel='Column (pixel)', ylabel='Row (pixel)')
axes[1].imshow(actual_input, cmap='gray', vmin=0, vmax=255)
axes[1].set(title='Actual CNN input: 28 x 28', xlabel='Column (pixel)', ylabel='Row (pixel)',
            xticks=[0, 14, 27], yticks=[0, 14, 27])
image_bytes = BytesIO()
fig.savefig(image_bytes, format='png', dpi=160, bbox_inches='tight')
display(NotebookImage(data=image_bytes.getvalue()))
plt.close(fig)
display(Markdown('左图是本次读取的 PNG，右图是裁剪、缩放和居中后的实际输入。'
                 '模型分数来自 softmax，不是经过校准的正确概率。此单图结果不代替第 5 节的完整测试集评估。'))
# %% [markdown]
# <a id="software-launch"></a>
#
# ### 7.7 桌面识别系统界面及功能展示
#
# 注意：需要 `app.py`、`predict.py` 和 `outputs/digit_cnn_inference.pt` 随项目保留。
# %%
# 本单元可单独运行；“全部运行”只显示按钮，不会自动弹出识别窗口。
import os
import sys
import html
import subprocess
from pathlib import Path
from IPython.display import display


def find_demo_project():
    for folder in (Path.cwd(), *Path.cwd().parents):
        if (folder / 'app.py').is_file() and (folder / 'predict.py').is_file():
            return folder.resolve()
    return Path.cwd().resolve()


demo_project = find_demo_project()
if '_desktop_demo_state' not in globals():
    _desktop_demo_state = {'process': None}


def start_desktop_demo():
    """用当前 Notebook 解释器启动桌面程序，返回子进程，不阻塞内核。"""
    previous = _desktop_demo_state.get('process')
    if previous is not None and previous.poll() is None:
        return '识别窗口已经启动，请切换到“手写数字识别 | MNIST”窗口。'
    required = [demo_project / 'app.py', demo_project / 'predict.py',
                demo_project / 'outputs' / 'digit_cnn_inference.pt']
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError('启动界面需要完整项目，缺少：' + '；'.join(missing))
    log_file = demo_project / 'outputs' / 'desktop_demo.log'
    creation_flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    with log_file.open('ab') as log:
        process = subprocess.Popen(
            [sys.executable, str(demo_project / 'app.py')],
            cwd=str(demo_project), stdout=log, stderr=subprocess.STDOUT,
            creationflags=creation_flags,
        )
    _desktop_demo_state.update(process=process, log_file=log_file)
    return ('已启动识别进程，模型加载后显示窗口。解释器：' + sys.executable
            + '。若窗口未出现，请点击“检查运行状态”。')


def desktop_demo_status():
    process = _desktop_demo_state.get('process')
    if process is None:
        return '尚未从本单元启动桌面程序。'
    exit_code = process.poll()
    if exit_code is None:
        return '识别进程正在运行。若窗口被遮挡，可用 Alt+Tab 切换。'
    if exit_code == 0:
        return '识别窗口已正常关闭，可以再次点击启动。'
    log = _desktop_demo_state['log_file'].read_text(encoding='utf-8', errors='replace')[-2000:]
    return f'识别进程退出，退出码 {exit_code}。启动日志：\n{log}'


try:
    import ipywidgets as widgets
except ImportError:
    print('当前内核缺少 ipywidgets。请使用已配置的项目 .venv 内核。')
    print('也可以在一个代码单元中执行 start_desktop_demo() 启动。')
else:
    start_button = widgets.Button(description='启动识别系统', icon='play', button_style='success',
                                  layout=widgets.Layout(width='190px'))
    status_button = widgets.Button(description='检查运行状态', icon='info-circle',
                                   layout=widgets.Layout(width='170px'))
    status_text = widgets.HTML(value='已准备。点击“启动识别系统”打开桌面窗口。')

    def show_demo_message(action):
        try:
            message = action()
        except (OSError, ValueError, RuntimeError) as exc:
            message = '启动未完成：' + str(exc)
        status_text.value = '<pre style="white-space:pre-wrap">' + html.escape(message) + '</pre>'

    start_button.on_click(lambda _: show_demo_message(start_desktop_demo))
    status_button.on_click(lambda _: show_demo_message(desktop_demo_status))
    display(widgets.VBox([widgets.HBox([start_button, status_button]), status_text]))
# %% [markdown]
# ### 7.8 现场演示与提问准备
#
# 建议先用第7.1～7.5节讲清模块和函数分类，再点击启动按钮演示：
#
# 1. 点击“随机样图”，对照真实标签、实际模型输入和预测数字，说明真实标签没有送入模型。
# 2. 点击“打开图片”，选择本节生成的 `outputs/defense_demo_7.png`，展示外部图片经过裁剪和居中的实际输入。
# 3. 点击“手写”，写入一个数字，演示笔宽、撤销和清空，再点击“识别数字”。手写模式需要主动点击识别。
# 4. 指出 MNIST 测试准确率与真实鼠标手写效果的区别。当前软件没有在线训练或个人适配，识别可能出错。
#
# <details>
# <summary>展开：软件部分常见追问</summary>
#
# | 问题 | 对应实现与回答要点 |
# |---|---|
# | 为什么要分两个文件？ | 让界面与图像处理、推理分开；预测模块既能被 GUI 调用，也能从命令行使用 |
# | 模型是什么时候加载的？ | 初始化通过 `after_idle(init_model)` 延后加载，保存在 `self.model`；不是每点一次识别就重新训练 |
# | `after_idle` 是否表示多线程？ | 不表示；回调仍在Tkinter事件循环中执行，较长任务仍可能让界面等待 |
# | 左侧显示图就是模型输入吗？ | 左侧是显示适配，右侧预览才对应 `model_input`；显示缩放不替代原图 |
# | 什么决定使用哪条输入分支？ | `self.source` 为 `draw`、`file` 或 `mnist`，`recognize()` 据此选图和预处理 |
# | 为什么标准样图跳过裁剪？ | 已经是规格化的28×28灰度图；保留像素可与批量测试对应 |
# | 撤销如何实现？ | 每次落笔前复制画布入栈，最多32份；撤销时弹出恢复，清空会清除栈 |
# | 实际送入模型的是什么？ | 归一化后的 float32 张量，形状为 `(1,1,28,28)`；真实标签不属于输入 |
# | Top3百分比是否保证正确？ | 只是softmax模型分数，未经校准；三项未重新归一化，合计也不要求100% |
# | 画空白图会怎样？ | 外部预处理检查对比度和笔画范围，抛出 `ValueError`，界面捕获后显示提示 |
# | Notebook是否调用完整的app.py源码？ | 按钮启动项目中的 `app.py`；Notebook中的预处理函数用于独立演示，完整GUI仍在工程文件中 |
#
# </details>
# %% [markdown]
# <a id="defense-summary"></a>
#
# ## 8. 总结
#
# ### 8.1 结论
# %%
from IPython.display import Markdown, display

# 使用前面实际运行得到的实验结果，不重新训练。
display(Markdown(
    '本课设完成了 MNIST 数据预处理、两层 CNN 训练与学习率对照、独立测试评估，以及桌面识别系统。'
    f'根据验证集选择的学习率为 **{selected["lr"]:g}**，检查点为第 **{selected["epoch"]}** 轮，'
    f'该轮验证准确率为 **{selected["val_acc"]:.2%}**。'
    f'在独立的 **{len(truth):,}** 张测试图上，正确分类 **{correct:,}** 张，'
    f'错分 **{len(truth)-correct:,}** 张，测试准确率为 **{accuracy:.2%}**，'
    f'宏平均 F1 为 **{metrics["macro avg"]["f1-score"]:.4f}**。'
    '软件支持鼠标手写、本地图片与 MNIST 随机样图，能够显示实际模型输入、预测数字和前三类分数。'
))
# %% [markdown]
# ### 8.2 不足与改进
#
# MNIST图片比较规范，鼠标书写的大小、位置、粗细和形态差异很大，我们在手写后进行预测时发现，若我们的手写体与训练集的字体差异比较大时，会导致预测效果大打折扣。经过多次手写预测实验，我们发现大部分数字通过我们采用的深度卷积算法能达到较为不错的识别效果，最为不稳定的数字是4和9，会经常误判成9和7。因此，经过我们小组成员的讨论，我们认为可以另收集独立鼠标手写样本，拓充数据集，以得到更准确的预测效果
# %% [markdown]
# ### 8.3 成员分工
#
# | 成员 | 负责方向 | 具体工作 | 对应代码与内容 |
# |---|---|---|---|
# | 滕泰旭 | 数据处理与模型设计 | 负责 MNIST 数据读取、训练与验证划分、归一化和数据探索；负责 CNN 结构、尺寸变化及参数量的整理与讲解。 | Notebook 第1～3节；experiment.py 的数据与模型部分。 |
# | 卢子豪 | 训练与性能评估 | 负责训练流程、学习率对照及验证集选模；负责测试指标、混淆矩阵、随机预测和错例分析，以及模型导出部分的整理与讲解。 | Notebook 第4～6节；experiment.py 的训练与评估部分，train.py。 |
# | 黎广源 | 软件实现与报告整合 | 负责桌面界面、事件绑定、图片预处理、模型加载与推理及现场演示；负责 Notebook 的主要撰写、章节组织与内容整合。 | Notebook 第7节及全文整合；app.py、predict.py。 |
# %% [markdown]
# ### 8.4 参考资料
#
# LeCun, Y., Cortes, C., & Burges, C. J. C. (n.d.). *The MNIST database of handwritten digits*. [MNIST 作者主页](http://yann.lecun.com/exdb/mnist/)。
#
# 本项目使用 MNIST 官方训练集和测试集。
# %% [markdown]
# ### 8.5 AI 使用说明
#
# 本初稿使用智能体辅助设计实验、编写 Notebook以及项目代码、配置运行环境并执行训练。Notebook为我们生成了Notebook的初稿，我们在此基础上进行了大量的修改，主要先跟AI说清楚了我们ipynb文件答辩的讲解要点明确我们每一部分想要将哪些内容，AI帮我们将源代码合适的内容进行搬运，我们在此基础上再次进行确认、微调和修正，输出表图来自实际程序运行。
