# mini-nankagochat

![mini-nankagochat logo](mini-nankagochat.svg)

`mini-nankagochat` 是一个超小型、单文件的教学版 GPT 项目，用来帮助理解大语言模型最核心的结构：

- tokenizer
- 训练样本切窗
- self-attention
- transformer block
- 训练循环
- 自回归生成

这个仓库刻意不保留原始 `nanochat` 的完整工程结构，只保留最小可运行版本，方便学习和讲解。

## 文件说明

- `mini_nankagochat.py`：主代码，单文件即可运行
- `mini-nankagochat.svg`：项目图标
- `README.md`：项目说明

## 运行方式

先确认本机已经安装 Python 和 PyTorch。

```powershell
python .\mini_nankagochat.py
```

如果你的系统里 `python` 命令不可用，也可以显式指定解释器，例如：

```powershell
C:/Users/Lenovo/AppData/Local/Programs/Python/Python312/python.exe .\mini_nankagochat.py
```

如果还没有安装 PyTorch，可先执行：

```powershell
python -m pip install torch
```

## 这个项目会做什么

运行脚本后，它会：

1. 用代码里内置的几条简单对话构造训练数据
2. 训练一个非常小的 GPT-like 模型
3. 用 `user: hi\nassistant:` 作为提示词生成一段文本

因为模型很小、数据也很少，所以输出通常不会特别自然。它的目的不是效果，而是帮助理解结构。

## 适合学习的重点

如果你正在读代码，推荐按这个顺序看：

1. `MiniTokenizer`
2. `make_training_pairs`
3. `SelfAttention`
4. `Block`
5. `MiniNankagoChat.forward`
6. `train`
7. `generate`

## 说明

这个版本是一个独立的小教学项目，不依赖原始 `nanochat` 仓库中的其他脚本、数据或模型文件。
