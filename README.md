# cifar10-git-practice

本练习使用 PyTorch Tutorials 的 Training a Classifier 笔记本。

- 班级：机器241
- 姓名：唐智博
- 学号：32407700075

## 改进结果

在不改变网络结构（仍是 `3→6→16` 卷积 + `120→84→10` 全连接，62,006 个参数）的前提下，
只调整训练超参数，把测试集准确率从 **56% 提升到 67.21%**（6721 / 10000）：

- batch size：4 → 64
- 输入归一化：固定 [-1, 1] → CIFAR-10 逐通道均值/标准差
- 优化器：SGD lr=0.001 → Adam lr=1e-3，weight decay=5e-3
- 损失函数：交叉熵 + label smoothing 0.1
- 训练轮数：2 → 20，学习率使用 cosine 退火

## 文件说明

- `cifar10_tutorial.ipynb`：已重新执行的笔记本，除训练配置外新增了调参对比表、
  学习曲线、混淆矩阵和错例分析
- `train.py`：命令行训练与评估脚本，可复现最终结果，也可跑自己的配置
- `sweep.py`：超参数对比实验脚本（结果保存在 `runs/sweep_results.json`）

## 运行

```powershell
# 最终配置（20 轮，约 2 分钟）
.\.venv\Scripts\python.exe train.py --tag final --epochs 20 --batch-size 64 `
    --optimizer adam --lr 1e-3 --weight-decay 5e-3 --label-smoothing 0.1

# 超参数对比
.\.venv\Scripts\python.exe sweep.py
```

依赖：PyTorch、torchvision（CPU 版即可），执行 notebook 还需要 matplotlib、nbclient、ipykernel。
数据集会自动下载到 `./data`。
