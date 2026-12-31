# 歌词生成器（RNN / GRU · 周杰伦歌词）

用 PyTorch 在周杰伦歌词语料上训练一个**词级**循环神经网络语言模型（Embedding → RNN/GRU → Linear），
输入一个起始词，逐词预测生成一段歌词（支持 temperature、top-k 采样）。

## 效果样例

（`results/sample_outputs.txt`，由 `src/generate.py` 生成）

```
【起始词：暗号】
暗号 我常常在想 宇宙只有一颗太阳 为什么我的影子这么多  战胜幻像 我喜欢的世界 在感动中的季节 画面就连风吹都有 还有在你的微笑 在我忘记之前 我们拥有同样的流 让我们都

【起始词：想要】
想要你的微笑每天都能看到我 连上他有直升机 只让你飞到宇宙 你在我肩膀 深呼吸怕遗忘 因为张学友开始准备唱 为什么这么简单你的爱 我靠着稻草人你一直走 你说你眼睛来不放开 爱可不可以
```

## 训练结果

| 项 | 值 |
|---|---|
| 语料 | `data/jaychou_lyrics.txt`（5819 行，~6.3 万字） |
| 词表 | 5702 个词（jieba 分词 + 空格分隔符） |
| 训练样本 | 1337 个长度 32 的滑动窗口 |
| 模型 | Embedding(128) → GRU(256) → Linear(5702)，约 239 万参数 |
| 训练 | 50 epochs，Adam lr=1e-3，batch 32，GPU 约 0.25s/epoch |
| Loss | 6.94 → **0.27** |

![loss 曲线](results/loss_curve.png)

> 说明：语料很小，训练 50 轮后 loss 0.27 基本是"记住了语料"（过拟合），生成的句子都是歌词碎片拼接，不一定通顺——这是这个玩具项目的预期效果。

## 目录结构

```
lyrics-generator-rnn/
├── data/jaychou_lyrics.txt     # 语料
├── src/
│   ├── model.py                # 词表构建、Dataset、TextGenerator
│   ├── train.py                # 训练 + 画 loss 曲线
│   └── generate.py             # 加载模型生成歌词
├── results/
│   ├── loss_curve.png
│   ├── history.json
│   └── sample_outputs.txt
├── requirements.txt
└── .gitignore                  # 忽略 models/*.pth（模型太大不放仓库）
```

## 运行

```bash
pip install -r requirements.txt

# 训练（默认 50 轮；有 GPU 自动用 GPU）
python src/train.py --epochs 50 --batch-size 32

# 生成：起始词、长度、temperature、top-k 都可调
python src/generate.py --start 暗号 --length 60 --temperature 0.8 --top-k 20
```

训练会把模型保存到 `models/lyrics_gru.pth`（含词表和超参数），生成时从该文件读取。

## 原版 → 完善版改了什么

- **修复相对路径**：原代码写死 `03_RNN_LSTM/data/...`，只能在特定目录运行；现在用 `Path(__file__)` 定位。
- **修复 batch 末批维度 bug**：原代码 `hidden = init_hidden(5)` 写死 batch=5，最后一批不足 5 条会报错；改为按 `x.size(0)` 初始化。
- **修复 Dataset 索引 bug**：原 `start = idx` 只覆盖语料开头一小段，改为 `idx * num_chars` 覆盖全部语料。
- **支持 GPU** 训练（RTX 5060 上一个 epoch ~0.25s）。
- **生成改为 temperature + top-k 采样**：原来 argmax 容易反复输出同一个词，现在可调随机性。
- **模型/词表保存成一个 ckpt**，生成脚本独立可用。
- 增加 loss 曲线、训练历史与样例输出；代码拆成 `model.py / train.py / generate.py`。
