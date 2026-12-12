"""Predict one centered digit with the locally trained CNN."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / 'outputs' / 'digit_cnn_inference.pt'
MAX_IMAGE_PIXELS = 16_000_000


def open_image(path):
    """Read an image without keeping the file open after returning."""
    # 打开图片文件，函数结束后自动关闭文件，不会一直占用文件句柄
    with Image.open(path) as img:
        if img.width * img.height > MAX_IMAGE_PIXELS:
            raise ValueError('图片过大，请先缩小到 1600 万像素以内。')
        return ImageOps.exif_transpose(img)


def grayscale_image(image):
    #     """
    # 如果用户上传一张 PNG，数字笔画以外的地方是透明区域。直接转灰度的时候，Pillow 会给透明位置填充一个默认颜色，很可能变成灰色，干扰模型识别。所以 grayscale_image 专门识别这块透明区域，手动填上合适的背景色。
    # 把图片转为灰度图，专门处理带透明通道（alpha）的图片：
    # 根据不透明区域的灰度，自动选择背景色（黑/白），避免透明部分变成乱灰。
    # """
        # 判断：图片没有透明通道，直接转灰度 'L' 就完事
    if 'A' not in image.getbands() and 'transparency' not in image.info:
        return image.convert('L')
    # 判断：图片有透明通道，需要手动处理
    rgba = image.convert('RGBA')
    # 先把 RGB 部分转灰度
    gray = rgba.convert('L')
    # 单独取出透明度通道 A
    alpha = rgba.getchannel('A')
    # 判定：alpha ≥128 → 认为这个位置是不透明、有效的内容
    opaque = np.asarray(alpha) >= 128
    visible = np.asarray(gray)[opaque]
    # 如果有效内容偏亮（中位数>127），背景用黑色 0；否则背景用白色 255
    background = 0 if visible.size and np.median(visible) > 127 else 255
    # 合成：用原图灰度图、纯色背景、alpha 蒙版，合成一张不带透明的灰度图
    return Image.composite(gray, Image.new('L', rgba.size, background), alpha)


def preprocess(image):
    """Convert a single digit to light ink on a dark 28x28 canvas."""
    #preprocess 负责把用户输入的任意图片规范化，统一成模型需要的 28×28 黑底亮笔画灰度图，过滤无效图片，提升识别准确率。
    #转为灰度图，同时处理透明通道
    grayscale = grayscale_image(image)
    # 拿到整张图灰度的最小、最大值
    low, high = grayscale.getextrema()
    # 对比度太低，看不出笔画，直接报错
    if high - low < 15:
        raise ValueError('没有找到清晰笔画。请写入一个数字，或换一张对比度更高的图片。')
    # 自动对比度拉伸，拉开明暗差距
    grayscale = ImageOps.autocontrast(grayscale)
    pixels = np.asarray(grayscale)
     # 取出图片四周一圈边界像素
    border = np.concatenate((pixels[0], pixels[-1], pixels[1:-1, 0], pixels[1:-1, -1]))
    # 如果边框偏亮，说明是白底黑字 → 反转，变成黑底亮字，和模型习惯对齐(模型偏好：希望输入是黑底、亮笔画)
    if np.median(border) > 127:
        grayscale = ImageOps.invert(grayscale)
    # 二值化：大于50置255，其余置0，再用 getbbox 找到笔画包围盒
    bounds = grayscale.point(lambda value: 255 if value > 50 else 0).getbbox()
    if not bounds:
        raise ValueError('没有找到数字笔画。')
    # 把数字单独裁出来
    digit = grayscale.crop(bounds)
    if max(digit.size) < max(2, round(min(grayscale.size) * 0.09)):
        raise ValueError('笔画太小，请写大一些或裁掉图片里多余的留白。')
    # 缩放：最长边缩到 20，给四周留一点边距，不要贴满 28×28
    scale = 20 / max(digit.size)
    digit = digit.resize(tuple(max(1, round(side * scale)) for side in digit.size), Image.Resampling.LANCZOS)
    # 新建 28×28 画布，把数字居中粘贴上去
    canvas = Image.new('L', (28, 28))
    canvas.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))
    return canvas

# Python 的缓存装饰器。模型文件比较大，反复加载会慢、占资源，避免多次加载。模型文件比较大，反复加载会慢、占资源，避免多次加载。
@lru_cache(maxsize=1)
def load_model(path=MODEL_FILE):
    # 加载  模型，放到 CPU 上，并且切换为评估模式
    return torch.jit.load(str(path), map_location='cpu').eval()


def classify(image, model):
    """Return three (digit, score) pairs from the exact 28x28 model input."""
    # 校验：输入必须是灰度图、尺寸严格 28×28，和网络输入要求一致
    if image.mode != 'L' or image.size != (28, 28):
        raise ValueError('CNN 输入必须是 28×28 灰度图。')
    # 转成 numpy 数组 → 转为 torch 张量；增加 batch、通道维度；像素归一化到 0~1 -》[1, 1, 28, 28]
    x = torch.from_numpy(np.array(image, dtype=np.float32))[None, None].div_(255)
    # 推理模式：关闭梯度计算，提速、省显存
    with torch.inference_mode():
        # 模型原始输出（logits）经过 softmax，变成各类别的概率。取概率最高的 3 类
        probs, digits = model(x).softmax(1).topk(3)
    # 打包成 [(数字, 概率), ...] 列表返回，给界面展示 Top3    
    return list(zip(digits[0].tolist(), probs[0].tolist()))


@lru_cache(maxsize=2)
def mnist_examples(download=False):
    from torchvision.datasets import MNIST
    # ROOT / 'data'：数据集存放的文件夹；
    # train=False：加载测试集（不是训练集），用来拿样图测试；
    # download=download：传 True 时，如果本地没有数据集，自动从网上下载；False 就不下载，只读取本地已有的。
    return MNIST(ROOT / 'data', train=False, download=download)


def main():
    # 这个 main() 是命令行入口函数，作用：支持不打开 GUI，直接在终端跑识别。可以传图片路径，或者指定 MNIST 测试集序号，输出识别结果。
    # 搭建命令行解析器，用来读取你在终端输入的参数。
    parser = argparse.ArgumentParser(description=__doc__)
    #互斥参数组：--image 和 --index 不能同时给，二选一。
    # --image：传入图片文件路径，识别你自己的图片；
    # --index：指定 MNIST 测试集里样本下标，识别数据集自带的图。
    src = parser.add_mutually_exclusive_group()
    src.add_argument('--image', type=Path, help='Path to a clean image with one handwritten digit')
    src.add_argument('--index', type=int, help='MNIST test sample index (default: 0)')
    #args = parser.parse_args()：解析命令行输入，放到 args。
    args = parser.parse_args()
    if not MODEL_FILE.exists():
        parser.error('Run train.py first to produce the trained model.')
    if args.image is None:
        # 加载 MNIST 测试集，需要时自动下载；
        # index 默认 0，校验下标范围，防止越界；
        # 取出图片和它真实标签 truth，打印出来。
        test = mnist_examples(download=True)
        index = 0 if args.index is None else args.index
        if not 0 <= index < len(test):
            parser.error(f'Index must be in 0..{len(test) - 1}.')
        image, truth = test[index]
        print(f'MNIST test sample #{index}; true digit: {truth}')
    else:
        try:
            image = preprocess(open_image(args.image))
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            parser.error(str(exc))
    # 用TorchScript 格式保存的 CNN（卷积神经网络）手写数字分类模型进行推理，传入预处理好的 28×28 灰度图、加载好的模型，返回概率最高的前 3 个 (数字, 概率)。
    result = classify(image, load_model())
    print(f'Predicted digit: {result[0][0]}')
    print('Top 3 scores: ' + ', '.join(f'{d}: {p:.2%}' for d, p in result))
    preview = ROOT / 'outputs' / 'prediction_input.png'
    image.resize((224, 224), Image.Resampling.NEAREST).save(preview)
    print(f'Processed input: {preview}')


if __name__ == '__main__':
    main()
