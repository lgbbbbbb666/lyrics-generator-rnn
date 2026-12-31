# -*- coding: utf-8 -*-
"""歌词生成器模型定义与数据工具（GRU 版本，可切换 RNN）

保留原项目思路：
- 用 jieba 把歌词切成词，按词建立词表（word-level）
- 每句话末尾加上空格 token 作为分隔
- Dataset 把整段语料切成固定长度 num_chars 的 (x, y) 窗口，y 是 x 右移一位
- TextGenerator: Embedding -> RNN/GRU -> Linear
"""

import jieba
import torch
import torch.nn as nn
from torch.utils.data import Dataset


def build_vocab(data_path):
    """按词建立词表并返回：(词表list, 词->id 字典, 整段语料id列表)"""
    unique_words = []
    all_words = []

    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            words = jieba.lcut(line)
            all_words.append(words)
            for word in words:
                if word not in unique_words:
                    unique_words.append(word)

    # 原代码依赖词表里存在 " "（句子分隔符），这里做一个保护
    if " " not in unique_words:
        unique_words.append(" ")

    word_to_index = {word: i for i, word in enumerate(unique_words)}

    corpus_idx = []
    for words in all_words:
        corpus_idx.extend(word_to_index[w] for w in words)
        corpus_idx.append(word_to_index[" "])  # 每句结尾加空格分隔

    return unique_words, word_to_index, corpus_idx


class LyricsDataset(Dataset):
    """把整段语料按 num_chars 步进切窗口，x 和 y 错一位（预测下一个词）。"""

    def __init__(self, corpus_idx, num_chars=32):
        self.corpus_idx = corpus_idx
        self.num_chars = num_chars
        self.number = max(1, (len(corpus_idx) - 1) // num_chars)

    def __len__(self):
        return self.number

    def __getitem__(self, idx):
        start = min(idx * self.num_chars, len(self.corpus_idx) - self.num_chars - 1)
        end = start + self.num_chars
        x = self.corpus_idx[start:end]
        y = self.corpus_idx[start + 1:end + 1]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


class TextGenerator(nn.Module):
    """Embedding -> (RNN / GRU) -> Linear"""

    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256,
                 num_layers=1, rnn_type="GRU"):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.ebd = nn.Embedding(vocab_size, embed_dim)
        if rnn_type.upper() == "RNN":
            self.rnn = nn.RNN(embed_dim, hidden_dim, num_layers)
        elif rnn_type.upper() == "LSTM":
            self.rnn = nn.LSTM(embed_dim, hidden_dim, num_layers)
        else:
            self.rnn = nn.GRU(embed_dim, hidden_dim, num_layers)
        self.out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, inputs, hidden):
        # inputs: (batch, seq_len)
        embd = self.ebd(inputs)                 # (batch, seq_len, embed_dim)
        output, hidden = self.rnn(embd.transpose(0, 1), hidden)  # (seq_len, batch, hidden)
        output = self.out(output.reshape(-1, self.hidden_dim))   # (seq_len*batch, vocab)
        return output, hidden

    def init_hidden(self, batch_size, device):
        return torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
