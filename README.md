# BriLLM-Implementation

本项目是上海交通大学 Bri LLM 论文的实现，包含了模型的训练、微调和推理代码。同时，我们还实现了一个简单的 tokenizer 用于文本的序列化和反序列化。

## 项目结构

```
brillm_project/
├── data/
│   └── test_data.txt
├── src/
│   ├── model.py
│   ├── train.py
│   ├── inference.py
│   └── tokenizer.py
├── venv/  (虚拟环境，未包含在 Git 中)
├── .gitignore
└── README.md
```

- `data/test_data.txt`: 用于训练和测试的小规模数据集。
- `src/model.py`: 包含了 BriLLM 模型的核心实现。
- `src/train.py`: 用于训练和微调 BriLLM 模型的脚本。
- `src/inference.py`: 用于使用训练好的模型进行文本推理的脚本。
- `src/tokenizer.py`: 简单的文本 tokenizer 实现。
- `venv/`: Python 虚拟环境，用于隔离项目依赖。
- `.gitignore`: Git 忽略文件，排除了虚拟环境和模型权重文件。

## 环境设置

1.  **克隆仓库**：
    ```bash
    git clone https://github.com/Tom505915-Zhang/BriLLM-Implementation.git
    cd BriLLM-Implementation
    ```

2.  **创建并激活虚拟环境**：
    ```bash
    python3.11 -m venv venv
    source venv/bin/activate
    ```

3.  **安装依赖**：
    ```bash
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    ```

## 使用指南

### 1. 数据准备

`data/test_data.txt` 文件包含用于训练和测试的示例数据。每行代表一个序列，数字之间用空格分隔。例如：

```
10 20 30 40
50 60 70
```

在 `train.py` 中，每个序列的最后一个数字被视为目标 token，前面的数字作为输入序列。

### 2. 训练和微调模型

运行 `train.py` 脚本来训练 BriLLM 模型。训练完成后，模型权重 (`brillm_model.pth`) 和 tokenizer 词汇表 (`tokenizer_vocab.txt`) 将被保存到 `src/` 目录下。

```bash
cd src
source ../venv/bin/activate
python train.py
```

### 3. 文本推理

运行 `inference.py` 脚本来使用训练好的模型进行文本生成。该脚本会加载模型和 tokenizer，并根据给定的输入文本生成后续文本。

```bash
cd src
source ../venv/bin/activate
python inference.py
```

### 4. Tokenizer

`src/tokenizer.py` 提供了一个简单的 `SimpleTokenizer` 类，用于将文本转换为数字序列，并将数字序列转换回文本。它在训练过程中根据训练数据构建词汇表，并在推理时使用该词汇表。

## 注意事项

- 本项目中的 BriLLM 模型是一个简化实现，主要用于演示论文中的核心概念（SiFu 机制）。
- 训练数据规模较小，模型性能有限，仅用于功能验证。
- 虚拟环境 `venv/` 和模型权重文件 `brillm_model.pth`、`tokenizer_vocab.txt` 已添加到 `.gitignore` 中，不会被推送到 Git 仓库。

## 许可证

本项目基于上海交通大学 Bri LLM 论文实现，遵循原论文的许可协议。

