# -*- coding: utf-8 -*-
"""用训练好的歌词模型生成一段歌词

运行：
    python src/generate.py --start 暗号 --length 60 --temperature 0.8 --top-k 20
"""

import argparse
from pathlib import Path

import torch

from model import TextGenerator

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    vocab = ckpt["vocab"]
    cfg = ckpt["config"]
    model = TextGenerator(
        len(vocab),
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg.get("num_layers", 1),
        rnn_type=cfg.get("rnn_type", "GRU"),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, vocab


@torch.no_grad()
def generate(model, vocab, start_word, length, device, temperature=0.8, top_k=20):
    word_to_index = {w: i for i, w in enumerate(vocab)}
    if start_word not in word_to_index:
        print(f"[提示] 词表里没有“{start_word}”，改用词表第一个词“{vocab[0]}”")
        start_word = vocab[0]

    idx = word_to_index[start_word]
    hidden = model.init_hidden(1, device)
    generated = [idx]

    for _ in range(length):
        x = torch.tensor([[idx]], dtype=torch.long, device=device)
        output, hidden = model(x, hidden)
        logits = output[-1] / max(temperature, 1e-6)

        # top-k 采样，避免 argmax 反复输出同一个词
        k = min(top_k, logits.size(-1))
        top_values, top_indices = torch.topk(logits, k)
        probs = torch.softmax(top_values, dim=-1)
        next_idx = top_indices[torch.multinomial(probs, 1)].item()

        generated.append(next_idx)
        idx = next_idx

    return "".join(vocab[i] for i in generated)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=str(MODELS_DIR / "lyrics_gru.pth"))
    parser.add_argument("--start", default="暗号")
    parser.add_argument("--length", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab = load_model(args.ckpt, device)
    text = generate(model, vocab, args.start, args.length, device,
                    temperature=args.temperature, top_k=args.top_k)
    print(text)


if __name__ == "__main__":
    main()
