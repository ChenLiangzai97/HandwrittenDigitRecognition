# 手写数字实验室

在同一块画板上写一个数字，比较多个网络的预测结果。训练、测试和画板共用模型加载接口。

## 快速开始

建议使用 Python 3.12 虚拟环境。在仓库根目录运行以下命令。仅使用 CPU 时，可以先安装 CPU 版 PyTorch 和 torchvision，避免下载 CUDA 依赖。

```bash
python -m pip install -r requirements.txt
python train.py --config configs/mlp.yaml configs/cnn.yaml
python app.py
```

首次训练会下载 MNIST。打开终端显示的本地地址，在画板上写一个数字，勾选要比较的实验。画板变化时自动预测，也可以点击「识别」。左侧预览展示实际输入，右侧显示十类 softmax 概率。清空画板会清除结果。训练新模型后重启应用刷新实验列表。

只想验证流程时，可先运行 `python train.py --config configs/mlp.yaml --epochs 1`。训练自动选择 CUDA 或 CPU，可用 `--device cpu` 指定。

## 比较实验

```bash
tensorboard --logdir experiments
python evaluate.py --checkpoint experiments/*/best.pt
python -m unittest -v
```

通配符示例适用于 Bash。在 PowerShell 中可用以下命令传入全部权重路径。

```powershell
$weights = (Get-ChildItem experiments/*/best.pt).FullName
python evaluate.py --checkpoint $weights
```

每次训练在 `experiments/模型名_日期_时间_微秒/` 独立保存合并配置、TensorBoard 日志、逐轮指标和验证准确率最高的 best.pt。评测在权重旁生成 best.test.json，包含测试准确率、交叉熵、混淆矩阵（行是真值，列是预测）、参数量和推理耗时。

- 默认从 60,000 个训练样本固定划分 55,000 个训练、5,000 个验证。相同种子下划分和洗牌独立于网络初始化。测试集 10,000 张仅用于最终评测。
- 基线使用 Adam 和交叉熵。对比架构时保持种子、训练轮数、学习率和批大小一致。单次结果仅供参考，正式比较建议重复多个种子。
- 耗时为批大小 1、预热 20 次后连续 200 次前向的平均值，不含图像处理。比较时固定设备和线程数。linear_conv_macs 仅统计显式 Linear、Conv2d 层乘加次数，其他算子和注意力矩阵乘法未计入。
- 画板将笔迹等比缩放到 20×20 范围，按重心放入 28×28 黑底画布。鼠标笔迹与 MNIST 有分布差异，建议另收集每类至少 10 个手写样本评估实际体验。

## 加入新架构

例如添加一个线性分类器，只需两个文件。文件名同时作为模型注册名，使用合法的 Python 标识符。

**models/linear.py**

```python
from torch import nn


class Model(nn.Sequential):
    def __init__(self, bias=True):
        super().__init__(nn.Flatten(), nn.Linear(784, 10, bias=bias))
```

**configs/linear.yaml**

```yaml
model: linear
params:
  bias: true
```

运行 `python train.py --config configs/linear.yaml`。模型接收形状为 [B, 1, 28, 28]、取值在 [0, 1] 的浮点灰度图，B 表示批大小。输出 [B, 10] 的原始分类分数，训练前不要做 softmax。需要切分图像块等操作时，在模型内部完成。

配置会按顶层字段覆盖 configs/base.yaml。params 传给模型构造函数。可以为同一模型写多份配置。权重文件包含配置和参数，复现实验请保留对应版本的模型代码。数据和实验目录默认不上传 GitHub。

## 首次基线结果

Python 3.12、PyTorch 2.6.0 CPU、torchvision 0.21.0，OMP_NUM_THREADS=3，默认配置训练 5 轮，种子 42。以下为单次实测。

| 模型 | 验证准确率 | 测试准确率 | 参数量 | 单张前向 |
|---|---:|---:|---:|---:|
| MLP | 97.06% | 97.46% | 235,146 | 0.050 ms |
| CNN | 98.58% | 98.60% | 105,866 | 0.185 ms |
