#!/usr/bin/env python3
"""
ESP Chat LM -- trains a ~14M-parameter byte-level LLaMA-style model on your PC's GPU,
then exports it as int8 for the ESP32-P4 (fits in 32 MB PSRAM: ~15 MB weights).

Stage 1 (pretrain):  TinyStories text (downloaded automatically) -> teaches English.
Stage 2 (chat tune): guff_qa_dataset.jsonl + ai_actions_dataset.jsonl in "Q: ... / A: ..." format -> teaches to answer.

Usage:   python train_esp_chat.py [--pretrain-mb 200] [--pretrain-steps 6000] [--chat-steps 1500]
Output:  esp_chat_14m.espl   (int8 weights for the P4)   +   esp_chat_14m.pt  (PyTorch checkpoint)

Architecture (the P4 engine must match this exactly):
  byte tokenizer: ids 0..255 = raw bytes, 256=BOS, 257=EOS, 258=PAD (vocab 272, padded)
  RMSNorm (eps 1e-5), RoPE on adjacent pairs (2i,2i+1) theta=10000, SwiGLU FFN
  silu(w1 x) * (w3 x) -> w2,  tied token embedding / output head, no biases.
"""
import argparse, json, math, os, random, struct, sys, time, urllib.request
import torch, torch.nn as nn, torch.nn.functional as F

VOCAB, BOS, EOS, PAD = 272, 256, 257, 258
DIM, LAYERS, HEADS, HIDDEN, SEQ, GROUP = 384, 8, 6, 1024, 512, 64

HERE = os.path.dirname(os.path.abspath(__file__))


class RMSNorm(nn.Module):
    def __init__(s, d):
        super().__init__(); s.w = nn.Parameter(torch.ones(d))
    def forward(s, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5).to(x.dtype) * s.w


def rope_tables(T, hd, device):
    i = torch.arange(0, hd // 2, device=device).float()
    f = 1.0 / (10000 ** (2 * i / hd))
    a = torch.arange(T, device=device).float()[:, None] * f[None, :]
    return a.cos(), a.sin()          # (T, hd/2)


def apply_rope(x, cos, sin):          # x: (B,T,H,hd)
    B, T, H, hd = x.shape
    x = x.float().reshape(B, T, H, hd // 2, 2)
    x0, x1 = x[..., 0], x[..., 1]
    c, s = cos[:T][None, :, None, :], sin[:T][None, :, None, :]
    return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], -1).reshape(B, T, H, hd)


class Block(nn.Module):
    def __init__(s):
        super().__init__()
        s.n1, s.n2 = RMSNorm(DIM), RMSNorm(DIM)
        s.wq, s.wk, s.wv, s.wo = [nn.Linear(DIM, DIM, bias=False) for _ in range(4)]
        s.w1 = nn.Linear(DIM, HIDDEN, bias=False)
        s.w2 = nn.Linear(HIDDEN, DIM, bias=False)
        s.w3 = nn.Linear(DIM, HIDDEN, bias=False)
    def forward(s, x, cos, sin):
        B, T, _ = x.shape; hd = DIM // HEADS
        h = s.n1(x)
        v = s.wv(h).view(B, T, HEADS, hd)
        q = apply_rope(s.wq(h).view(B, T, HEADS, hd), cos, sin).to(v.dtype)
        k = apply_rope(s.wk(h).view(B, T, HEADS, hd), cos, sin).to(v.dtype)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        x = x + s.wo(a.transpose(1, 2).reshape(B, T, DIM))
        h = s.n2(x)
        return x + s.w2(F.silu(s.w1(h)) * s.w3(h))


class LM(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb = nn.Embedding(VOCAB, DIM)
        s.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
        s.norm = RMSNorm(DIM)
        for m in s.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0, 0.02)
        for b in s.blocks:                      # scaled init for residual outs
            nn.init.normal_(b.wo.weight, 0, 0.02 / math.sqrt(2 * LAYERS))
            nn.init.normal_(b.w2.weight, 0, 0.02 / math.sqrt(2 * LAYERS))
    def forward(s, idx, targets=None):
        cos, sin = rope_tables(idx.shape[1], DIM // HEADS, idx.device)
        x = s.emb(idx)
        for b in s.blocks: x = b(x, cos, sin)
        logits = F.linear(s.norm(x), s.emb.weight)
        if targets is None: return logits
        return logits, F.cross_entropy(logits.float().view(-1, VOCAB), targets.view(-1), ignore_index=-100)


def nparams(m): return sum(p.numel() for p in m.parameters())


# ----------------------------------------------------------------------------- data
def fetch_stories(mb):
    path = os.path.join(HERE, "tinystories_%dmb.txt" % mb)
    if os.path.exists(path) and os.path.getsize(path) > mb * 900_000: return path
    url = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"
    print("Downloading first %d MB of TinyStories ..." % mb)
    req = urllib.request.Request(url, headers={"Range": "bytes=0-%d" % (mb * 1_000_000 - 1), "User-Agent": "esp-chat"})
    with urllib.request.urlopen(req) as r, open(path, "wb") as f:
        done = 0
        while True:
            b = r.read(1 << 20)
            if not b: break
            f.write(b); done += len(b)
            print("\r  %d MB" % (done >> 20), end="", flush=True)
    print(); return path


def load_qa():
    seen, out = set(), []
    for fn in ("guff_qa_dataset.jsonl", "ai_actions_dataset.jsonl"):   # Q&A about the OS + "do things" actions
        p = os.path.join(HERE, fn)
        if not os.path.exists(p):
            print("  (missing %s - skipped)" % fn); continue
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line: continue
            j = json.loads(line)
            q, a = j["prompt"].strip(), j["answer"].strip()
            if q.lower().startswith("guff "): q = q[5:]
            if len(q.encode()) > 96: continue                      # the board truncates prompts at 96 bytes
            key = (q.lower(), a)
            if key in seen: continue
            seen.add(key); out.append((q, a))
    return out


def enc_qa(q, a):
    ids = [BOS] + list(("Q: " + q + "\nA: ").encode("utf-8"))
    n_prompt = len(ids)
    ids += list(a.encode("utf-8")) + [EOS]
    return ids[:SEQ], n_prompt


# ----------------------------------------------------------------------------- train
def lr_at(step, total, base, warm=100):
    if step < warm: return base * (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def run_steps(model, dev, get_batch, steps, lr, label, accum=1):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, fused=(dev == "cuda"))
    model.train(); t0 = time.time()
    for st in range(steps):
        for g in opt.param_groups: g["lr"] = lr_at(st, steps, lr)
        tot = 0.0
        for _ in range(accum):
            x, y = get_batch()
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                _, loss = model(x.to(dev), y.to(dev))
            (loss / accum).backward(); tot += loss.item() / accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if st % 50 == 0 or st == steps - 1:
            print("[%s] step %5d/%d  loss %.3f  lr %.2e  %.0fs" % (label, st, steps, tot, opt.param_groups[0]["lr"], time.time() - t0), flush=True)


@torch.no_grad()
def generate(model, dev, prompt, n=200, temp=0.5):
    model.eval()
    ids = [BOS] + list(prompt.encode("utf-8"))
    for _ in range(n):
        x = torch.tensor([ids[-SEQ:]], device=dev)
        lg = model(x)[0, -1].float()
        lg[BOS] = -1e9; lg[PAD] = -1e9; lg[259:] = -1e9
        if temp <= 0: t = int(lg.argmax())
        else: t = int(torch.multinomial(F.softmax(lg / temp, -1), 1))
        if t == EOS: break
        ids.append(t)
    return bytes([i for i in ids[1:] if i < 256]).decode("utf-8", "replace")


# ----------------------------------------------------------------------------- export
def q8(w):
    w = w.detach().float().cpu().reshape(-1, GROUP)
    s = w.abs().amax(1).clamp(min=1e-8) / 127.0
    q = torch.round(w / s[:, None]).clamp(-127, 127).to(torch.int8)
    return q.numpy().tobytes(), s.numpy().astype("<f4").tobytes()


def export(model, path):
    sd = {k: v for k, v in model.state_dict().items()}
    with open(path, "wb") as f:
        f.write(b"ESPL"); f.write(struct.pack("<8i", 1, DIM, HIDDEN, LAYERS, HEADS, VOCAB, SEQ, GROUP))
        def fl(t): f.write(t.detach().float().cpu().numpy().astype("<f4").tobytes())
        def qt(t):
            a, b = q8(t); f.write(a); f.write(b)
        qt(sd["emb.weight"])
        for i in range(LAYERS):
            p = "blocks.%d." % i
            fl(sd[p + "n1.w"])
            for n in ("wq", "wk", "wv", "wo"): qt(sd[p + n + ".weight"])
            fl(sd[p + "n2.w"])
            for n in ("w1", "w2", "w3"): qt(sd[p + n + ".weight"])
        fl(sd["norm.w"])
    print("Exported %s  (%.1f MB)" % (path, os.path.getsize(path) / 1e6))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain-mb", type=int, default=200)
    ap.add_argument("--pretrain-steps", type=int, default=6000)
    ap.add_argument("--chat-steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "(no GPU found - this will be very slow)")
    torch.manual_seed(1); random.seed(1)
    model = LM().to(dev); print("Parameters: %.2fM" % (nparams(model) / 1e6))
    ckpt = os.path.join(HERE, "esp_chat_14m.pt")

    # ---- stage 1
    if a.pretrain_steps > 0:
        import numpy as np
        data = torch.from_numpy(np.frombuffer(open(fetch_stories(a.pretrain_mb), "rb").read(), dtype=np.uint8).copy())
        n = len(data) - SEQ - 2
        def batch1():
            ix = torch.randint(0, n, (a.batch,))
            x = torch.stack([data[i:i + SEQ] for i in ix]); y = torch.stack([data[i + 1:i + SEQ + 1] for i in ix])
            return x.long(), y.long()
        run_steps(model, dev, batch1, a.pretrain_steps, 1e-3, "pretrain")
        torch.save(model.state_dict(), ckpt)
        print("Sample story:", generate(model, dev, "Once upon a time", 200)[:300])

    # ---- stage 2
    qa = load_qa(); print("Chat pairs:", len(qa))
    exs = [enc_qa(q, ans) for q, ans in qa]
    def batch2():
        xs, ys = [], []
        for _ in range(min(a.batch, 16)):
            ids, npr = random.choice(exs)
            x = ids[:-1] + [PAD] * (SEQ - len(ids) + 1)
            y = [-100] * (npr - 1) + ids[npr:] + [-100] * (SEQ - len(ids) + 1)
            xs.append(x[:SEQ]); ys.append(y[:SEQ])
        return torch.tensor(xs), torch.tensor(ys)
    run_steps(model, dev, batch2, a.chat_steps, 3e-4, "chat")
    torch.save(model.state_dict(), ckpt)

    print("\n--- chat test ---")
    for q, _ in random.sample(qa, min(6, len(qa))):
        print("Q:", q); print("A:", generate(model, dev, "Q: " + q + "\nA: ", 160, 0.2)); print()
    export(model, os.path.join(HERE, "esp_chat_14m.espl"))
    print("Done. Copy esp_chat_14m.espl to the repo / SD card as the P4 model.")


if __name__ == "__main__":
    main()
