"""Offline desktop application for single-digit recognition."""
# 导入标准库
#Python 内置标准库，用来生成随机数。这里用来随机挑选一张 MNIST 样图。
import random
#Python 自带 GUI 图形界面库，用来做窗口、按钮、画布、标签。
import tkinter as tk
#Python 标准库，用来安全、方便地处理文件路径（获取文件名、后缀等）。
from pathlib import Path
#filedialog：tkinter 的子模块，弹出文件选择窗口；
# messagebox：tkinter 的子模块，弹出提示 / 报错弹窗；
# ttk：tkinter 的增强组件库，样式更好看的按钮、进度条。
from tkinter import filedialog, messagebox, ttk

# 导入第三方库
# PyTorch，第三方深度学习库。
import torch
# PIL（Pillow）：第三方图像处理库，Python Imaging Library。
# Image：基础图像对象，打开、新建图片；
# ImageDraw：在图片上绘图（这里用来画手写笔画）；
# ImageOps：图像操作，缩放、填充、翻转；
# ImageTk：把 Pillow 图片转成 tkinter 可以显示的图像格式，衔接 GUI。
from PIL import Image, ImageDraw, ImageOps, ImageTk

# 从预测模块导入需要的函数与常量（模型加载、预处理、分类等）
from predict import MODEL_FILE, classify, grayscale_image, load_model, mnist_examples, open_image, preprocess


# 界面配色常量
BG = '#F2F5F4'
SURFACE = '#FFFFFF'
INK = '#172825'
MUTED = '#4E6460'
LINE = '#CDD8D4'
PALE = '#E4EFEB'
TEAL = '#075A49'
BROWN = '#953E27'
PAD_SIZE = 320       # 手写画板画布大小
PREVIEW_SIZE = 140   # 模型输入预览图大小
FONT = 'Microsoft YaHei UI'


def text(parent, value='', *, size=10, bold=False, color=INK, bg=SURFACE, **options):
    """封装一个快速创建文字标签的工具函数，简化重复代码"""
    return tk.Label(parent, text=value, bg=bg, fg=color,
                    font=(FONT, size, 'bold' if bold else 'normal'), **options)


class DigitApp:
    """手写数字识别桌面应用主类，封装全部界面、绘图、识别逻辑"""
    def __init__(self, root):
        self.root = root                 # 主窗口对象
        self.model = None                # 保存加载好的神经网络模型
        self.source = 'draw'             # 当前输入来源：draw / file / mnist
        self.source_image = None         # 外部加载进来的图片对象
        self.truth = None                # MNIST样图对应的真实标签
        self.drawing = Image.new('L', (PAD_SIZE, PAD_SIZE), 255)  # 手写画板，灰度图，底色白色（255）
        self.undo_stack = []             # 撤销栈，保存绘图历史
        self.stroke = None               # 记录画笔上一个点，用来连线
        self.pad_photo = self.preview_photo = None  # 保存图片对象，防止tk被垃圾回收
        self.previous_example = None     # 记录上一次随机取的MNIST索引，避免重复
        self.brush_width = tk.IntVar(root, 19)  # 画笔宽度变量，绑定滑动条

        # 窗口基础设置
        root.title('手写数字识别 | MNIST')
        root.configure(bg=BG)
        root.geometry('1000x685')#设置窗口的初始大小
        root.minsize(865, 640)#设置窗口的最小大小，用户不能将窗口设置的比这个更小

        self.build_ui()         # 搭建所有界面组件
        self.reset_result()     # 清空识别结果
        self.set_source('draw', '手写画板')
        self.render_pad()       # 刷新画板显示
        root.after_idle(self.init_model)  # 空闲时加载模型，不阻塞界面

    def build_ui(self):
        """构建整个GUI界面布局"""
        # 头部区域：标题 + 模型状态
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill='x', padx=30, pady=(24, 18))
        text(header, '手写数字识别', size=23, bold=True, bg=BG).pack(side='left')
        self.model_status = text(header, '加载模型中', size=10, bold=True, bg=BG, color=TEAL)
        self.model_status.pack(side='right', anchor='s', pady=4)

        # 主体区域，左右分栏，中间分割线
        body = tk.Frame(self.root, bg=SURFACE, highlightbackground=LINE, highlightthickness=1)
        body.pack(fill='both', expand=True, padx=30)
        body.columnconfigure(0, weight=5, uniform='side')
        body.columnconfigure(2, weight=4, uniform='side')
        body.rowconfigure(0, weight=1)
        tk.Frame(body, bg=LINE, width=1).grid(row=0, column=1, sticky='ns')

        # 左侧：输入区域（画板、按钮、笔刷、识别按钮）
        left = tk.Frame(body, bg=SURFACE, padx=22, pady=16)
        left.grid(row=0, column=0, sticky='nsew')
        text(left, '01  输入图像', size=13, bold=True).pack(anchor='w')

        actions = tk.Frame(left, bg=SURFACE)
        actions.pack(fill='x', pady=(12, 8))
        ttk.Button(actions, text='手写', command=self.use_drawing).pack(side='left', padx=(0, 6))
        ttk.Button(actions, text='打开图片', command=self.choose_image).pack(side='left', padx=(0, 6))
        ttk.Button(actions, text='随机样图', command=self.show_example).pack(side='left')

        # 手写画布
        self.pad = tk.Canvas(left, width=PAD_SIZE, height=PAD_SIZE, bg=SURFACE,
                             highlightthickness=1, highlightbackground=LINE, cursor='crosshair')
        self.pad.pack(pady=(2, 7))
        self.pad_item = self.pad.create_image(1, 1, anchor='nw')
        # 绑定鼠标事件：按下、拖动、松开
        self.pad.bind('<ButtonPress-1>', self.start_stroke)
        self.pad.bind('<B1-Motion>', self.move_stroke)
        self.pad.bind('<ButtonRelease-1>', self.end_stroke)

        # 工具行：撤销、清空、笔宽滑块
        tools = tk.Frame(left, bg=SURFACE)
        tools.pack(fill='x', pady=(0, 8))
        self.undo_button = ttk.Button(tools, text='撤销', command=self.undo, width=6)
        self.undo_button.pack(side='left', padx=(0, 5))
        self.clear_button = ttk.Button(tools, text='清空', command=self.clear, width=6)
        self.clear_button.pack(side='left')
        self.brush = tk.Scale(tools, from_=9, to=29, orient='horizontal', length=97, showvalue=False,
                              variable=self.brush_width, bg=SURFACE, troughcolor=PALE, highlightthickness=0)
        self.brush.pack(side='right')
        text(tools, '笔宽', color=MUTED).pack(side='right', padx=(0, 4))

        # 识别按钮
        self.recognize_button = tk.Button(left, text='识别数字', command=self.recognize, borderwidth=0,
                                          font=(FONT, 11, 'bold'), pady=8, bg=TEAL, fg=SURFACE,
                                          activebackground='#064839', activeforeground=SURFACE,
                                          disabledforeground='#DCE9E6', cursor='hand2', state='disabled')
        self.recognize_button.pack(fill='x')

        # 右侧：识别结果展示区
        right = tk.Frame(body, bg=SURFACE, padx=24, pady=16)
        right.grid(row=0, column=2, sticky='nsew')
        text(right, '02  识别结果', size=13, bold=True).pack(anchor='w')

        comparison = tk.Frame(right, bg=SURFACE)
        comparison.pack(fill='x', pady=(20, 12))
        # 模型输入预览（28×28）
        model_input = tk.Frame(comparison, bg=SURFACE)
        model_input.pack(side='left', anchor='n')
        text(model_input, '模型输入 · 28 × 28', size=9, color=MUTED).pack(anchor='w', pady=(0, 6))
        self.preview = tk.Canvas(model_input, width=PREVIEW_SIZE, height=PREVIEW_SIZE,
                                 bg='#15211F', highlightthickness=0)
        self.preview.pack()
        self.preview_item = self.preview.create_image(0, 0, anchor='nw')

        # 预测数字展示
        prediction = tk.Frame(comparison, bg=SURFACE)
        prediction.pack(side='left', fill='x', expand=True, anchor='n', padx=(22, 0))
        text(prediction, '预测数字', size=9, color=MUTED).pack(anchor='w', pady=(0, 6))
        self.digit_label = text(prediction, '–', size=55, color=TEAL, bold=True)
        self.digit_label.pack(anchor='w')
        self.truth_label = text(prediction, '真实标签  –', size=10, color=MUTED)
        self.truth_label.pack(anchor='w')

        tk.Frame(right, bg=LINE, height=1).pack(fill='x', pady=(8, 12))
        text(right, '模型分数  /  TOP 3', size=10, bold=True).pack(anchor='w', pady=(0, 8))
        self.score_rows = []
        # 循环生成3行，展示top3预测结果、概率、进度条
        for _ in range(3):
            row = tk.Frame(right, bg=SURFACE)
            row.pack(fill='x', pady=3)
            digit = text(row, '–', size=11, bold=True, width=2)
            digit.pack(side='left')
            score = text(row, '–', size=10, color=MUTED, width=9, anchor='e')
            score.pack(side='right')
            bar = ttk.Progressbar(row, maximum=100, style='Result.Horizontal.TProgressbar', length=80)
            bar.pack(side='left', fill='x', expand=True, padx=(5, 1), pady=5)
            self.score_rows.append((digit, score, bar))

        # 底部状态栏
        footer = tk.Frame(self.root, bg=BG)
        footer.pack(fill='x', padx=30, pady=(8, 11))
        self.source_label = text(footer, bg=BG, color=MUTED)
        self.source_label.pack(side='left')
        self.status_label = text(footer, bg=BG, color=MUTED)
        self.status_label.pack(side='right')

    def init_model(self):
        """加载训练好的神经网络模型，捕获加载异常"""
        try:
            torch.set_num_threads(2)  # 限制 PyTorch 最多使用 2 个 CPU 线程，避免模型推理时占用大量 CPU，把电脑卡慢。
            self.model = load_model()
        except (OSError, RuntimeError, ValueError):
            #修改提示文字
            self.model_status.configure(text='模型不可用', fg=BROWN)
            messagebox.showerror('无法载入模型', f'请先运行 train.py 生成有效的模型文件。\n\n{MODEL_FILE}',
                                 parent=self.root)
        else:
            #修改提示文字
            self.model_status.configure(text='CNN   /   CPU')
            self.set_status('就绪')
            self.recognize_button.configure(state='normal')

    def set_status(self, value, error=False):
        """更新底部提示文字，出错时变色"""
        self.status_label.configure(text=value, fg=BROWN if error else MUTED)

    def set_source(self, mode, label, image=None, truth=None):
        """切换输入来源：手写 / 文件 / MNIST样图，更新界面提示"""
        self.source, self.source_image, self.truth = mode, image, truth
        self.source_label.configure(text=f'来源：{label}')
        self.pad.configure(cursor='crosshair' if mode == 'draw' else 'arrow')
        self.truth_label.configure(text=f'真实标签  {truth if truth is not None else "–"}')
        self.sync_tools()

    def sync_tools(self):
        """同步工具按钮状态：只有手写模式才可以撤销、清空、调笔宽"""
        #当前为手写模式切stack不为空，则可以撤销
        is_drawing = self.source == 'draw'
        self.undo_button.configure(state='normal' if is_drawing and self.undo_stack else 'disabled')
        self.clear_button.configure(state='normal' if is_drawing and self.undo_stack else 'disabled')
        self.brush.configure(state='normal' if is_drawing else 'disabled')

    def use_drawing(self):
        """切换到手写画板模式"""
        self.set_source('draw', '手写画板')
        self.render_pad()
        self.reset_result()
        self.set_status('就绪')

    def choose_image(self):
        """弹出文件选择框，加载本地图片"""
        path = filedialog.askopenfilename(parent=self.root, title='打开单个手写数字图片', filetypes=[
            ('图片', '*.png *.jpg *.jpeg *.bmp *.webp'), ('所有文件', '*.*'),
        ])
        if path:
            self.load_path(path)

    def load_path(self, path):
        """根据路径打开图片，异常捕获，加载后自动识别"""
        try:
            image = open_image(path)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            messagebox.showerror('无法打开图片', f'请检查文件格式与大小。\n\n{exc}', parent=self.root)
            return
        name = Path(path).name
        short_name = name if len(name) <= 25 else name[:18] + '…' + Path(path).suffix[:6]
        self.set_source('file', short_name, image)
        self.render_pad()
        #加载完图片自动调用识别函数，跑模型预测，输出识别结果。
        self.recognize()

    def show_example(self):
        """随机加载一张MNIST标准样图，自动识别并显示真实标签"""
        try:
            dataset = mnist_examples()
            index = random.randrange(len(dataset))
            if index == self.previous_example:
                # 避免重复加载同一张图片
                index = (index + 1) % len(dataset)
            image, truth = dataset[index]
        except (OSError, RuntimeError):
            # MNIST 样图加载失败
            self.set_status('本机缺少 MNIST 样图，可照常手写或打开图片。', error=True)
            return
        self.previous_example = index
        self.set_source('mnist', f'MNIST #{index}', image, truth)
        self.render_pad()
        self.recognize()

    def render_pad(self):
        """刷新画板显示：手写图或者外部图片"""
        if self.source == 'draw':
            view = self.drawing
        else:
            view = (self.source_image.convert('RGB') if self.source_image.mode == 'RGB'
                    else grayscale_image(self.source_image))
            # 根据照片的不同来源使用不同插值方式
            mode = Image.Resampling.NEAREST if self.source == 'mnist' else Image.Resampling.LANCZOS
            # 调整大小，保持宽高比，居中，放到白色底板上
            view = ImageOps.contain(view, (PAD_SIZE, PAD_SIZE), mode)
            # 居中放到白色底板上
            surround = Image.new('RGB', (PAD_SIZE, PAD_SIZE), SURFACE)
            surround.paste(view, ((PAD_SIZE - view.width) // 2, (PAD_SIZE - view.height) // 2))
            view = surround
        #把 Pillow 图片转成 tkinter 画布可以识别的图片对象
        self.pad_photo = ImageTk.PhotoImage(view, master=self.root)
        self.pad.itemconfigure(self.pad_item, image=self.pad_photo)

    @staticmethod
    def point(event):
        """把鼠标坐标限制在画布范围内，防止越界"""
        return tuple(max(0, min(PAD_SIZE - 1, value - 1)) for value in (event.x, event.y))

    def start_stroke(self, event):
        """鼠标按下：开始一条笔画，保存画布快照用于撤销"""
        if self.source != 'draw':
            return
        self.undo_stack.append(self.drawing.copy())
        if len(self.undo_stack) > 32:
            self.undo_stack.pop(0)
        self.stroke = self.point(event)
        self.draw_segment(self.stroke, self.stroke)
        self.reset_result()
        self.set_status('待识别')
        self.sync_tools()

    def move_stroke(self, event):
        """鼠标拖动：连续画线"""
        if self.stroke is not None:
            position = self.point(event)
            self.draw_segment(self.stroke, position)
            self.stroke = position

    def end_stroke(self, _event):
        """鼠标松开，结束当前笔画"""
        self.stroke = None

    def draw_segment(self, start, end):
        """绘制线段+圆点端点，模拟圆润画笔效果"""
        d = ImageDraw.Draw(self.drawing)
        width = self.brush_width.get()
        d.line([start, end], fill=20, width=width)
        r = width // 2
        for x, y in (start, end):
            d.ellipse((x - r, y - r, x + r, y + r), fill=20)
        self.render_pad()

    def undo(self):
        """撤销：弹出栈里保存的上一版画布"""
        if self.source == 'draw' and self.undo_stack:
            self.drawing = self.undo_stack.pop()
            self.use_drawing()

    def clear(self):
        """清空画板，重置撤销栈"""
        if self.source == 'draw':
            self.drawing = Image.new('L', (PAD_SIZE, PAD_SIZE), 255)
            self.undo_stack.clear()
            self.use_drawing()

    def reset_result(self):
        """清空识别结果区所有显示内容"""
        self.preview.itemconfigure(self.preview_item, image='')
        self.preview_photo = None
        self.digit_label.configure(text='–')
        for digit, score, bar in self.score_rows:
            digit.configure(text='–')
            score.configure(text='–')
            bar['value'] = 0

    def recognize(self):
        """核心识别流程：预处理 → 送入模型推理 → 渲染结果"""
        self.reset_result()
        if self.model is None:
            self.set_status('模型尚不可用', error=True)
            return
        try:
            # 根据来源选择待预测图片
            if self.source == 'mnist':
                model_input = self.source_image
            else:
                model_input = preprocess(self.drawing if self.source == 'draw' else self.source_image)
            result = classify(model_input, self.model)
        except ValueError as exc:
            self.set_status(str(exc), error=True)
            return
        # 渲染识别结果
        self.preview_photo = ImageTk.PhotoImage(model_input.resize((PREVIEW_SIZE, PREVIEW_SIZE),
                                                                   Image.Resampling.NEAREST), master=self.root)
        #将结果展示在界面上
        self.preview.itemconfigure(self.preview_item, image=self.preview_photo)
        prediction = result[0][0]
        # 更新预测结果到标签
        self.digit_label.configure(text=str(prediction))
        # 填充top3预测结果、百分比、进度条
        for (digit, score, bar), (value, probability) in zip(self.score_rows, result):
            digit.configure(text=str(value))
            score.configure(text=f'{probability:.2%}')
            bar['value'] = probability * 100
        # 判断是否识别正确
        self.set_status('识别完成' if self.truth is None else ('识别正确' if self.truth == prediction else '此样图识别有误'))


def main():
    """程序入口，创建主窗口，设置样式，启动事件循环"""
    root = tk.Tk()
    styles = ttk.Style(root)
    styles.theme_use('clam')
    # 按钮样式
    styles.configure('TButton', font=(FONT, 10), padding=(9, 5), foreground=INK, background=BG,
                     bordercolor=LINE, lightcolor=BG, darkcolor=BG)
    styles.map('TButton', background=[('active', PALE)], foreground=[('disabled', '#70807D')])
    # 进度条样式
    styles.configure('Result.Horizontal.TProgressbar', background='#258770', troughcolor=PALE,
                     bordercolor=PALE, lightcolor='#258770', darkcolor='#258770', thickness=8)
    DigitApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()