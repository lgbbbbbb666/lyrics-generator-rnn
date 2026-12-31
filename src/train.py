# -*- coding: utf-8 -*-
"""训练周杰伦歌词生成模型

运行：
    python src/train.py --epochs 50 --batch-size 32

输出：
    models/lyrics_gru.pth     模型权重 + 词表 + 超参数
    results/history.json      每个 epoch 的 loss
    results/loss_curve.png    训练损失曲线
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from model import build_vocab, LyricsDataset, TextGenerator

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "jaychou_lyrics.txt"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def plot_loss(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(1, len(history) + 1), history, marker="o", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("CrossEntropy Loss")
    ax.set_title("歌词生成模型训练损失曲线")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--rnn-type", default="GRU", choices=["RNN", "GRU", "LSTM"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("设备：", device)

    unique_words, word_to_index, corpus_idx = build_vocab(DATA_PATH)
    print(f"词表大小：{len(unique_words)}，语料 token 数：{len(corpus_idx)}")

    dataset = LyricsDataset(corpus_idx, args.seq_len)
    print(f"训练窗口数：{len(dataset)}")
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    model = TextGenerator(
        len(unique_words),
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        rnn_type=args.rnn_type,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    history = []
    for epoch in range(args.epochs):
        model.train()
        start_time, total_loss, iter_num = time.time(), 0.0, 0
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            hidden = model.init_hidden(x.size(0), device)  # 每个 batch 重新初始化隐状态
            output, _ = model(x, hidden)
            # 注意：模型输出是 (seq_len, batch, vocab) 的“时间优先”顺序，
            # 所以 y 也要转置成 (seq_len, batch) 再拉平，否则 target 会错位（原代码即如此处理）
            y_flat = torch.transpose(y, 0, 1).reshape(-1)
            loss = criterion(output, y_flat)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            iter_num += 1

        avg_loss = total_loss / max(iter_num, 1)
        history.append(avg_loss)
        print(f"Epoch {epoch + 1:3d}/{args.epochs} | loss {avg_loss:.4f} | "
              f"time {time.time() - start_time:.2f}s")

    ckpt = {
        "model_state_dict": model.state_dict(),
        "vocab": unique_words,
        "config": {
            "embed_dim": args.embed_dim,
            "hidden_dim": args.hidden_dim,
            "num_layers": 1,
            "rnn_type": args.rnn_type,
            "seq_len": args.seq_len,
        },
    }
    ckpt_path = MODELS_DIR / f"lyrics_{args.rnn_type.lower()}.pth"
    torch.save(ckpt, ckpt_path)
    (RESULTS_DIR / "history.json").write_text(
        json.dumps({"loss": history, "args": vars(args)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    plot_loss(history, RESULTS_DIR / "loss_curve.png")
    print("模型已保存：", ckpt_path)
    print("结果已保存：", RESULTS_DIR)


if __name__ == "__main__":
    main()
