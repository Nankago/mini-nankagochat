"""
mini_nankagochat.py

A tiny, single-file teaching version inspired by nanochat.
It keeps only the main structure:

1. tokenizer
2. dataset builder
3. GPT-like model
4. training loop
5. generation / chat demo

Run on Windows PowerShell:
    py -3 .\dev\mini_nankagochat.py
"""

from dataclasses import dataclass
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F


class MiniTokenizer:
    """
    Minimal tokenizer: split text into characters.

    Real nanochat uses a BPE tokenizer with special tokens.
    Here we keep only the core idea:
        text <-> token ids
    """
    """
    这里的 tokenizer 非常简单：把文本切成字符。
    """
    def __init__(self, texts):
        chars = sorted(set("".join(texts)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    @property
    def vocab_size(self):
        return len(self.stoi)

    def encode(self, text):
        return [self.stoi[ch] for ch in text]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)


def make_training_pairs(token_ids, block_size):
    """
    Convert one long token stream into many next-token prediction samples.

    x: current tokens
    y: next-token labels
    """
    """
    把一整段文本切成许多滑动窗口，让模型练习‘看前文猜下一个 token’
    """
    xs, ys = [], []
    for i in range(len(token_ids) - block_size):
        chunk = token_ids[i : i + block_size + 1]
        xs.append(chunk[:-1])
        ys.append(chunk[1:])
    return torch.tensor(xs), torch.tensor(ys)


class SelfAttention(nn.Module):
    """
    Small causal self-attention.

    This is the key idea behind GPT:
    each token can look at earlier tokens, but not future tokens.
    """
    """
    这里有两个关键词。

    1. self-attention
    表示序列内部 token 之间相互看。

    2. causal
    表示有“因果遮罩”：

    当前 token 可以看自己和前面
    不能看后面未来 token
    这就是 GPT 和 BERT 这类模型的重要区别之一。

    weights @ v————“让序列里的每个 token，从它前面所有 token 中，按相关程度挑重点、取信息、更新自己。”
    """
    def __init__(self, n_embd):
        super().__init__()
        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.query = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x):
        _, t, c = x.shape
        """
            q：负责发起查询
            k：负责和查询做匹配
            v：负责承载真正要传递的内容
        """
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        scores = q @ k.transpose(-2, -1) / math.sqrt(c)
        mask = torch.tril(torch.ones(t, t, device=x.device))
        scores = scores.masked_fill(mask == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        return weights @ v


class Block(nn.Module):
    """
    One transformer block:
    attention + feedforward + residual connections.
    """

    def __init__(self, n_embd):
        super().__init__()
        self.attn = SelfAttention(n_embd)
        self.ffn = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
        )
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))#x=x+"..."是残差连接，同时attn(self.ln1(x))意思是先 LayerNorm，而不是直接 attn(x)
        x = x + self.ffn(self.ln2(x))
        return x
        #attention 让 token 从上下文拿到信息
        # FFN 再把这些信息重新加工、压缩、组合、变形

@dataclass
class MiniNankagoChatConfig:
    vocab_size: int
    block_size: int = 32
    n_embd: int = 64
    n_layer: int = 2


class MiniNankagoChat(nn.Module):
    """
    A tiny GPT-like language model.

    Mapping to the real project:
    - token_emb: token embedding
    - pos_emb: positional embedding
    - blocks: transformer stack
    - lm_head: output layer over vocabulary
    """
    """
    
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.ModuleList([Block(config.n_embd) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)

    def forward(self, idx, targets=None):
        _, t = idx.shape
        pos = torch.arange(t, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
        #为什么训练目标却是“预测下一个 token” ，但logits 的形状是 (B, T, vocab_size)。
        #训练时如果只用最后一个位置，那会浪费大量监督信号。
        #推理时我们只关心“当前序列后面下一个 token 是什么”，所以只取最后一个位置
    @torch.no_grad()
    def generate(self, idx, max_new_tokens=40):
        #每次取当前上下文，预测一个下一个 token，把它接回输入，再继续预测，重复很多次。
        for _ in range(max_new_tokens):
            idx_crop = idx[:, -self.config.block_size :]
            logits, _ = self(idx_crop)
            next_token_logits = logits[:, -1, :]
            probs = F.softmax(next_token_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


def train(model, x, y, steps=300, lr=3e-3, batch_size=8):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()

    for step in range(steps):
        batch_idx = torch.randint(0, x.size(0), (batch_size,))
        xb = x[batch_idx]
        yb = y[batch_idx]

        _, loss = model(xb, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 50 == 0:
            print(f"step {step:03d} | loss {loss.item():.4f}")


def main():
    random.seed(42)
    torch.manual_seed(42)

    corpus = [
        "user: hi\nassistant: hello\n",
        "user: who are you\nassistant: i am mini-nankagochat\n",
        "user: what are you\nassistant: i am a tiny teaching model\n",
        "user: tell me a joke\nassistant: tiny models tell tiny jokes\n",
        "user: what is blue\nassistant: the sky is blue\n",
    ]

    tokenizer = MiniTokenizer(corpus)
    token_ids = tokenizer.encode("".join(corpus))

    config = MiniNankagoChatConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=24,
        n_embd=48,
        n_layer=2,
    )
    x, y = make_training_pairs(token_ids, config.block_size)
    model = MiniNankagoChat(config)

    print("Training mini-nankagochat...")
    train(model, x, y)

    model.eval()
    prompt = "user: hi\nassistant:"
    prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    output_ids = model.generate(prompt_ids, max_new_tokens=40)[0].tolist()

    print("\nPrompt:")
    print(prompt)
    print("\nGenerated:")
    print(tokenizer.decode(output_ids))


if __name__ == "__main__":
    main()
