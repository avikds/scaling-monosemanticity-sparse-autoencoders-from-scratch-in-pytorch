"""
Scaling Monosemanticity: Sparse Autoencoders from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Scaling Monosemanticity from scratch (Templeton et al., Anthropic, 2024, "Scaling Monosemanticity: Extracting
Interpretable Features from Claude 3 Sonnet"), at CPU size on a small TinyStories language model.

Story: train a 4-block GPT, cache its residual stream at the middle layer and scale it once for the whole dataset;
train the paper's sparse autoencoder (ReLU encoder, linear decoder, squared error plus an L1 penalty weighted by the
decoder column norms) at three sizes and print L0, variance explained and dead features; sweep features against steps
and fit the compute-optimal power laws; read features by activation bucket with a programmatic 0-3 rubric, compare
them with neurons, follow feature splitting across sizes and measure completeness against word frequency; steer the
model by clamping features; compare attribution with ablation. The paper's SAEs have up to 34 million features on a
production model; ours have up to 4,096 on a 64-wide stream, so the paper's numbers are printed for direction, not
size, and the closing section says what did not carry over.
"""
import re
import math
import time
import collections
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)


WORD_PATTERN = re.compile(r"[a-z]+|[0-9]|[^\sa-z0-9]")


def load_corpus(n_ctx=32, vocab_size=512, n_valid=1000):
    """TinyStories as rows of token ids: returns (train, valid, vocab).

    Each story is lower-cased and cut into words, digits and single punctuation marks. vocab is the list
    ["<bos>", "<unk>"] followed by the vocab_size - 2 most frequent tokens of the kept text (ties by spelling);
    every other token becomes "<unk>" (id 1). A row is "<bos>" (id 0) followed by the first n_ctx - 1 tokens of one
    story; shorter stories are dropped. The last n_valid rows are the validation set. train and valid are int64
    tensors of shape (rows, n_ctx)."""
    import dml_data
    rows = []
    for story in dml_data.load("tinystories").stories:
        words = WORD_PATTERN.findall(story[:12 * n_ctx].lower())
        if len(words) >= n_ctx - 1:
            rows.append(words[:n_ctx - 1])
    counts = collections.Counter(w for r in rows for w in r)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    vocab = ["<bos>", "<unk>"] + [w for w, _ in ranked[:vocab_size - 2]]
    ids = {w: i for i, w in enumerate(vocab)}
    data = torch.tensor([[0] + [ids.get(w, 1) for w in r] for r in rows])
    return data[:-n_valid], data[-n_valid:], vocab


class TinyBlock(nn.Module):
    """Pre-norm transformer block: x + attn(ln1(x)), then x + fc2(gelu(fc1(ln2(x)))).
    After every forward pass, self.last_neurons holds the MLP neurons gelu(fc1(ln2(x))), detached."""

    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.n_heads = n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.last_neurons = None

    def forward(self, x):
        B, n, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, n, 3, self.n_heads, d // self.n_heads).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(d // self.n_heads)
        att = att.masked_fill(torch.ones(n, n, dtype=torch.bool).triu(1), float("-inf")).softmax(-1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(B, n, d))
        h = F.gelu(self.fc1(self.ln2(x)))
        self.last_neurons = h.detach()
        return x + self.fc2(h)


class TinyGPT(nn.Module):
    """A small decoder-only language model, the model the sparse autoencoders are trained on.

    run_to(idx, layer) returns the residual stream after the first `layer` blocks, shape (B, n, d_model);
    run_from(x, layer) runs the remaining blocks, the final LayerNorm and the unembedding on such a residual stream
    and returns logits (B, n, vocab_size). So model(idx) == model.run_from(model.run_to(idx, layer), layer)."""

    def __init__(self, vocab_size, n_ctx, d_model=64, n_layers=4, n_heads=4, d_ff=256):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(n_ctx, d_model)
        self.blocks = nn.ModuleList([TinyBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    def run_to(self, idx, layer):
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(idx.shape[1]))
        for block in self.blocks[:layer]:
            x = block(x)
        return x

    def run_from(self, x, layer):
        for block in self.blocks[layer:]:
            x = block(x)
        return self.lm_head(self.ln_f(x))

    def forward(self, idx):
        return self.run_from(self.run_to(idx, 0), 0)


def train_gpt(model, data, steps=400, batch_size=32, lr=3e-3, seed=0):
    """Next-token training with AdamW and a cosine learning rate; returns the list of training losses."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    losses = []
    model.train()
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr * 0.5 * (1 + math.cos(math.pi * step / steps))
        idx = data[torch.randint(0, len(data), (batch_size,), generator=gen)]
        logits = model(idx[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), idx[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    model.eval()
    return losses


N_CTX, VOCAB, LAYER = 32, 512, 2
GPT_STEPS, TRAIN_ROWS, VALID_ROWS = 600, 3000, 600
SIZES, SAE_STEPS, LAM, LR, BATCH = (256, 1024, 4096), 3000, 5.0, 1e-3, 256
SWEEP_F, SWEEP_S = (64, 128, 256, 512, 1024), (250, 500, 1000, 2000)
STOP = {"the", "a", "an", "and", "to", "was", "he", "she", "it", "they", "of", "in", "his", "her", "with", "on", "said",
        "had", "is", "that", "for", "you", "i", "her", "at", "so", "were", "but", "up", "very", "be", "one", "all"}


def explain(acts, tokens, k=20):
    """A programmatic stand-in for the paper's automated explanation: the tokens that make up at least a fifth of the
    feature's k strongest activations (at least the most common one)."""
    top = torch.argsort(acts, descending=True, stable=True)[:k]
    top = top[acts[top] > 0]
    counts = collections.Counter(tokens[top].tolist())
    if not counts:
        return set()
    keep = {t for t, c in counts.items() if c >= max(1, len(top) // 5)}
    return keep or {counts.most_common(1)[0][0]}


def show(tokens, vocab):
    return " ".join(vocab[t] for t in tokens)


def level_curve(acts_matrix, cache, data, n=5):
    """Mean rubric score per activation bucket, averaged over the columns of acts_matrix (one feature or neuron each),
    and the same over every non-zero activation and over activations above a fifth of each column's maximum."""
    per_level, everything, kept = [[] for _ in range(n)], [], []
    for col in range(acts_matrix.shape[1]):
        acts = acts_matrix[:, col]
        if float(acts.max()) <= 0:
            continue
        concept = explain(acts, cache["tokens"])
        nz = torch.nonzero(acts > 0).flatten()
        scores = torch.zeros(len(acts), dtype=torch.long)
        scores[nz] = rubric_scores(data, cache["row"][nz], cache["pos"][nz], concept)
        for k, b in enumerate(specificity_by_level(acts, scores, n)):
            if b["mean"] is not None:
                per_level[k].append(b["mean"])
        everything.append(float(scores[nz].float().mean()))
        strong = acts > 0.2 * float(acts.max())
        kept.append(float(scores[strong].float().mean()))
    return [float(np.mean(v)) for v in per_level], float(np.mean(everything)), float(np.mean(kept))


def main():
    t0 = time.time()
    torch.manual_seed(0)

    # ---- 1. the model ----
    train_data, valid, vocab = load_corpus(N_CTX, VOCAB)
    model = TinyGPT(VOCAB, N_CTX)
    losses = train_gpt(model, train_data, steps=GPT_STEPS)
    with torch.no_grad():
        lg = model(valid[:256, :-1])
        held = float(F.cross_entropy(lg.reshape(-1, VOCAB), valid[:256, 1:].reshape(-1)))
    print(f"[1] TinyGPT on TinyStories: {len(train_data):,} training rows of {N_CTX} word-level tokens, vocabulary {VOCAB}.")
    print(f"    4 pre-norm blocks, d_model = 64, {sum(p.numel() for p in model.parameters()):,} parameters, {GPT_STEPS} AdamW updates:"
          f" training loss {np.mean(losses[:10]):.2f} to {np.mean(losses[-20:]):.2f}, held-out {held:.2f}.")
    print(f"    The SAEs read the residual stream after block {LAYER} of 4, the middle of the model.")
    print("    (paper: the middle layer of Claude 3 Sonnet, a production model whose size is not reported.)")

    # ---- 2. activations ----
    tr = cache_activations(model, train_data[:TRAIN_ROWS], LAYER)
    va = cache_activations(model, valid[:VALID_ROWS], LAYER)
    c = activation_scale(tr["resid"])
    X, XV = c * tr["resid"], c * va["resid"]
    print(f"\n[2] Cached {len(X):,} training tokens and {len(XV):,} held-out tokens (position 0, <bos>, dropped).")
    print(f"    Raw average squared norm {float(tr['resid'].pow(2).sum(1).mean()):.2f}; one scale c = {c:.4f} for every token makes it"
          f" {float(X.pow(2).sum(1).mean()):.2f} = D.")

    # ---- 3. three SAEs ----
    print(f"\n[3] Three SAEs with lambda = {LAM:g}, {SAE_STEPS} Adam steps of {BATCH} tokens, lr {LR:g} (about"
          f" {SAE_STEPS * BATCH / len(X):.1f} passes over the cache;")
    print("    the paper makes one pass). Measured on the held-out tokens:")
    print(f"      {'features':>8s} {'x D':>5s} {'L0':>6s} {'var. explained':>15s} {'dead':>7s} {'alive':>6s} {'decoder norms min / median / max':>34s}")
    saes = {}
    for n_feat in SIZES:
        sae = SparseAutoencoder(64, n_feat, seed=0)
        train_sae(sae, X, SAE_STEPS, lam=LAM, lr=LR, batch_size=BATCH)
        m = sae_metrics(sae, XV)
        saes[n_feat] = (sae, m)
        norms = sae.decoder_norms().detach()[m["alive"]]
        print(f"      {n_feat:8,d} {n_feat // 64:5d} {m['l0']:6.1f} {m['fve']:15.3f} {m['dead_fraction']:7.1%} {int(m['alive'].sum()):6d}"
              f"      {float(norms.min()):.3f} / {float(norms.median()):.3f} / {float(norms.max()):.3f}")
    print("    (paper, about 1M, 4M and 34M features: L0 below 300 and at least 65% of the variance explained for all")
    print("    three; dead fractions roughly 2%, 35% and 65%. No unit-norm constraint: the norms above are learned.)")

    # ---- 4. scaling laws ----
    runs = []
    for n_feat in SWEEP_F:
        for steps in SWEEP_S:
            sae = SparseAutoencoder(64, n_feat, seed=0)
            train_sae(sae, X, steps, lam=LAM, lr=LR, batch_size=BATCH)
            with torch.no_grad():
                runs.append({"F": n_feat, "S": steps, "loss": float(sae_loss(sae, XV, LAM)[0])})
    opt = compute_optimal(runs)
    print(f"\n[4] Sweep: F in {list(SWEEP_F)} by S in {list(SWEEP_S)} steps, everything else fixed; loss = MSE + {LAM:g} x L1 on"
          " held-out tokens.")
    print("    Compute-optimal runs (C = F x S):")
    for r in opt["frontier"]:
        print(f"      F = {r['F']:5d}  S = {r['S']:5d}  C = {r['F'] * r['S']:>9,d}  loss {r['loss']:.3f}")
    print(f"    Power-law fits on the frontier: loss ~ C^{opt['loss'][0]:.3f}, F* ~ C^{opt['F'][0]:.2f}, S* ~ C^{opt['S'][0]:.2f}"
          f" (the two exponents add to {opt['F'][0] + opt['S'][0]:.2f}).")
    faster = opt["F"][0] > opt["S"][0]
    print(f"    Optimal F grows {'faster' if faster else 'slower'} than optimal S here.")
    print("    (paper: loss falls roughly as a power law in compute; optimal F and S both grow as power laws, F somewhat")
    print("    faster than S at the budgets tested. No exponents are printed.)")

    # ---- 5. reading features ----
    sae, m = saes[1024]
    with torch.no_grad():
        fa = sae.encode(XV) * sae.decoder_norms()
    alive = torch.nonzero(m["alive"]).flatten()
    gen = torch.Generator().manual_seed(0)
    pick = alive[torch.randperm(len(alive), generator=gen)[:50]]
    print("\n[5] Reading the 1,024-feature SAE (feature activation = f_i x ||W_dec[:, i]||, held-out tokens).")
    shown = 0
    typical = float(fa[:, alive].max(dim=0).values.median())
    for j in pick.tolist():
        acts = fa[:, j]
        concept = explain(acts, va["tokens"])
        if shown == 3 or float(acts.max()) < 0.5 * typical or not any(vocab[t].isalpha() and vocab[t] not in STOP for t in concept):
            continue
        shown += 1
        top, buckets = activation_buckets(acts, n_top=2, n_buckets=5, per_bucket=1)
        print(f"    feature {j}, explanation {sorted(vocab[t] for t in concept)}, max activation {float(acts.max()):.2f}:")
        for label, ids in (("top", top), ("weakest bucket", buckets[0])):
            for k in ids.tolist():
                r, p = int(va["row"][k]), int(va["pos"][k])
                print(f"      {label:>14s} {float(acts[k]):5.2f}  ... {show(valid[r, max(1, p - 6):p].tolist(), vocab)} [{vocab[int(valid[r, p])]}]")
    curve_f, all_f, kept_f = level_curve(fa[:, pick], va, valid)
    neurons_prev = va["neurons"][:, 256:].clamp(min=0)
    npick = torch.randperm(neurons_prev.shape[1], generator=gen)[:50]
    curve_n, all_n, kept_n = level_curve(neurons_prev[:, npick], va, valid)
    print("    Specificity: mean rubric score (0-3, scored by program) per activation bucket, weakest first,")
    print("    50 random alive features against 50 random MLP neurons of block 2 (positive part):")
    print("      features: " + "  ".join(f"{v:.2f}" for v in curve_f) + f"   all non-zero {all_f:.2f}")
    print("      neurons:  " + "  ".join(f"{v:.2f}" for v in curve_n) + f"   all non-zero {all_n:.2f}")
    print("    (paper: strong activations are almost all scored highly; specificity falls as activation weakens;")
    print("    features are more specific than neurons of the previous layer.)")
    with torch.no_grad():
        f = sae.encode(XV)
        f_cut = torch.where(f > 0.2 * f.max(dim=0).values, f, torch.zeros_like(f))
        x_hat = sae.decode(f_cut)
        fve_cut = 1 - float((XV - x_hat).pow(2).sum()) / float((XV - XV.mean(0)).pow(2).sum())
    print(f"    Zeroing every activation below a fifth of its feature's maximum: mean score {all_f:.2f} -> {kept_f:.2f},"
          f" variance explained {m['fve']:.3f} -> {fve_cut:.3f}.")
    print("    (paper: rounding small activations to zero can improve specificity without much reconstruction error.)")
    best_n, _ = max_neuron_correlation(fa[:, alive], va["neurons"])
    best_r, _ = max_neuron_correlation(fa[:, alive], va["resid"])
    print(f"    Largest |correlation| with any of the {va['neurons'].shape[1]} MLP neurons of blocks 1-2: 0.3 or less for"
          f" {float((best_n <= 0.3).float().mean()):.0%} of alive features (median {float(best_n.median()):.2f});")
    print(f"    with any of the 64 residual-stream coordinates: 0.3 or less for {float((best_r <= 0.3).float().mean()):.0%}.")
    print("    (paper: 82% of features have no neuron in earlier layers with correlation above 0.3.)")

    # ---- 6. feature splitting ----
    dirs = {n: saes[n][0].feature_directions().detach()[:, saes[n][1]["alive"]] for n in SIZES}
    ids = {n: torch.nonzero(saes[n][1]["alive"]).flatten() for n in SIZES}
    print("\n[6] Feature splitting by cosine similarity of decoder directions (alive features, tau = 0.7):")
    split_example = None
    for small, large in ((256, 1024), (1024, 4096)):
        s = feature_splits(dirs[small], dirs[large], 0.7)
        ch = s["children"]
        dup = float((s["best"] >= 0.99).float().mean())
        print(f"      {small:,} -> {large:,}: {float((s['parent'] < 0).float().mean()):.1%} of the larger SAE's features are new;"
              f" {float((ch >= 2).float().mean()):.0%} of the smaller SAE's features have 2 or more children (largest: {int(ch.max())});")
        print(f"      {dup:.0%} of the larger SAE's features are near-copies (cosine 0.99 or more) of a smaller-SAE feature.")
        if small == 256:
            split_example = s
    with torch.no_grad():
        acts_small = saes[256][0].encode(XV)
        acts_large = saes[1024][0].encode(XV)
    words = lambda a: tuple(sorted(vocab[t] for t in explain(a, va["tokens"])))
    kid_words = {}
    for k in torch.nonzero(split_example["parent"] >= 0).flatten().tolist():
        if float(split_example["best"][k]) < 0.99:
            kid_words.setdefault(int(split_example["parent"][k]), []).append(k)
    p = max(kid_words, key=lambda q: (len({words(acts_large[:, ids[1024][k]]) for k in kid_words[q]}), len(kid_words[q])))
    kids = kid_words[p]
    print(f"    Example of a split: 256-SAE feature {int(ids[256][p])} {list(words(acts_small[:, ids[256][p]]))} and its children in the"
          f" 1,024-SAE that are not near-copies:")
    for k in kids[:6]:
        print(f"      feature {int(ids[1024][k]):4d}  cosine {float(split_example['best'][k]):.2f}  {list(words(acts_large[:, ids[1024][k]]))}")
    print("    (paper: a San Francisco feature of the 1M SAE splits into 2 features of the 4M SAE and 11 of the 34M SAE;")
    print("    larger SAEs also hold concepts with no analogue in smaller ones. Near-copies are not splitting: they are")
    print("    the same direction learned more than once, which a 64-wide stream with 1,024 features makes easy.)")

    # ---- 7. completeness ----
    freq = torch.bincount(tr["tokens"], minlength=VOCAB).double() / len(tr["tokens"])
    seen = torch.bincount(va["tokens"], minlength=VOCAB)
    words_ok = torch.tensor([i > 1 and vocab[i].isalpha() for i in range(VOCAB)]) & (freq > 0) & (seen > 0)
    print("\n[7] Completeness: a word counts as covered when one of the 5 features with the highest mean activation on it")
    print(f"    is explained by that word ({int(words_ok.sum())} words, frequencies from the training tokens).")
    print(f"      {'features':>8s} {'alive':>6s} {'1 / alive':>10s} {'50% crossing':>13s} {'covered':>8s}")
    crossings = {}
    for n_feat in SIZES:
        sae_n, m_n = saes[n_feat]
        with torch.no_grad():
            f_n = sae_n.encode(XV) * sae_n.decoder_norms()
        top = torch.topk(f_n, 20, dim=0).indices
        expl = torch.mode(va["tokens"][top], dim=0).values
        mean = torch.zeros(VOCAB, f_n.shape[1]).index_add_(0, va["tokens"], f_n) / seen.clamp(min=1)[:, None]
        mean[:, ~m_n["alive"]] = -1.0
        covered = (expl[torch.topk(mean, 5, dim=1).indices] == torch.arange(VOCAB)[:, None]).any(dim=1)
        centres, cov, cross = coverage_crossing(freq[words_ok], covered[words_ok], 8)
        n_alive = int(m_n["alive"].sum())
        crossings[n_feat] = (cross, 1 / n_alive)
        cross_s = "none" if cross is None else f"{cross:.2e}"
        print(f"      {n_feat:8,d} {n_alive:6d} {1 / n_alive:10.2e} {cross_s:>13s} {float(covered[words_ok].float().mean()):8.1%}")
    print("    (paper: for each SAE the crossing is consistently slightly below 1 / alive features, and larger SAEs cover")
    print("    rarer concepts.)")

    # ---- 8. steering ----
    sae, m = saes[1024]
    with torch.no_grad():
        f = sae.encode(XV)
        full = model(valid[:VALID_ROWS])
    max_act = f.max(dim=0).values
    top = torch.topk(f, 20, dim=0).indices
    mode = torch.mode(va["tokens"][top], dim=0)
    purity = (va["tokens"][top] == mode.values).float().mean(0)
    mean_pos = torch.zeros(VOCAB).index_add_(0, va["tokens"], va["pos"].float()) / seen.clamp(min=1)
    cands = []
    for j in torch.argsort(purity, descending=True).tolist():
        w = int(mode.values[j])
        if (m["alive"][j] and vocab[w].isalpha() and vocab[w] not in STOP and int(seen[w]) >= 20 and float(mean_pos[w]) >= 8
                and w not in [x[1] for x in cands]):
            cands.append((j, w))
        if len(cands) == 3:
            break
    prompt = valid[VALID_ROWS:VALID_ROWS + 100]
    mults = (0, 1, 2, 5, 10, 100)
    print("\n[8] Steering the 1,024-SAE: clamp one feature at every position to a multiple of its maximum activation,")
    print("    keep the error term. Score: probability mass on the 5 tokens the model most expects after the feature's")
    print("    word (when that word really is the current token), averaged over 100 held-out rows; entropy in nats.")
    print("      " + f"{'feature (word)':>20s}" + "".join(f"{f'{k}x':>13s}" for k in mults))
    steer_rows = []
    for j, w in cands:
        sel = va["tokens"] == w
        after = full[va["row"][sel], va["pos"][sel]].softmax(-1).mean(0)
        succ = torch.topk(after, 5).indices
        cells = []
        for k in mults:
            with torch.no_grad():
                out = clamp_feature(model, sae, prompt, LAYER, c, j, k * float(max_act[j])).softmax(-1)
            mass = float(out[:, 1:, succ].sum(-1).mean())
            ent = float(-(out * out.clamp_min(1e-12).log()).sum(-1).mean())
            cells.append((mass, ent))
        steer_rows.append((j, w, cells))
        print("      " + f"{f'{j} ({vocab[w]})':>20s}" + "".join(f"{f'{a:.2f} / {e:.1f}':>13s}" for a, e in cells))
    j, w, _ = steer_rows[0]
    start = valid[VALID_ROWS + 100, :8][None]
    for k in (0, 10):
        idx = start.clone()
        for _ in range(12):
            with torch.no_grad():
                nxt = clamp_feature(model, sae, idx, LAYER, c, j, k * float(max_act[j]))[0, -1].argmax()
            idx = torch.cat([idx, nxt.view(1, 1)], dim=1)
        print(f"    greedy, feature {j} at {k:>2d}x: {show(idx[0, 1:8].tolist(), vocab)} | {show(idx[0, 8:].tolist(), vocab)}")
    print("    (paper: Golden Gate Bridge at 10x, transit and code features at 5x; typical range -10x to 10x; around")
    print("    100x the model degenerates.)")

    # ---- 9. attribution against ablation ----
    att, abl, act, ov_act, ov_att = [], [], [], [], []
    for r in range(30):
        idx = valid[VALID_ROWS + 200 + r][None]
        pos = 24
        with torch.no_grad():
            ranked = model(idx)[0, pos].argsort(descending=True)
        good = int(idx[0, pos + 1])
        bad = int(ranked[0]) if int(ranked[0]) != good else int(ranked[1])
        res = attribution_and_ablation(model, sae, idx, LAYER, c, pos, good, bad)
        att += res["attribution"].tolist()
        abl += res["ablation"].tolist()
        act += (res["activation"] * sae.decoder_norms().detach()[res["features"]]).tolist()
        k = min(3, len(res["features"]))
        by_abl = set(torch.topk(res["ablation"].abs(), k).indices.tolist())
        ov_act.append(len(by_abl & set(torch.topk(res["activation"], k).indices.tolist())) / k)
        ov_att.append(len(by_abl & set(torch.topk(res["attribution"].abs(), k).indices.tolist())) / k)
    r_att = float(np.corrcoef(att, abl)[0, 1])
    r_act = float(np.corrcoef(act, abl)[0, 1])
    print(f"\n[9] Attribution against ablation: 30 held-out prompts, logit difference (true next token minus the model's")
    print(f"    top other guess) at position {pos}, every active feature ({len(abl):,} feature-prompt pairs).")
    print(f"    Correlation with the ablation effect: attribution {r_att:.2f}, activation {r_act:.2f}.")
    print(f"    About {len(abl) / 30:.0f} features are active per prompt. Of the top 3 by |ablation effect|, {np.mean(ov_att):.0%} are in the top 3")
    print(f"    by |attribution| and {np.mean(ov_act):.0%} in the top 3 by activation.")
    print("    (paper: about 0.81 for attribution and 0.12 for activation; in its multi-step example 8 of the 10 most")
    print("    attributed and 3 of the 10 most active features are among the 10 with the largest ablation effect.)")

    # ---- 10. what carried over ----
    yn = lambda cond: "reproduced" if cond else "NOT reproduced"
    deads = [saes[n][1]["dead_fraction"] for n in SIZES]
    print("\n[10] What this small run does and does not reproduce:")
    print(f"    - L0 below 300 and at least 65% variance explained for all three SAEs:"
          f" {yn(all(saes[n][1]['l0'] < 300 and saes[n][1]['fve'] >= 0.65 for n in SIZES))}.")
    print(f"    - The dead fraction grows with dictionary size: {yn(deads[0] < deads[1] < deads[2])}"
          f" ({', '.join(f'{d:.0%}' for d in deads)}; paper 2%, 35%, 65%, measured on 10^7 tokens).")
    print(f"    - Optimal F grows faster than optimal S: {yn(faster)}. The sweep is small (20 runs, one seed), so the")
    print("      exponents are rough; the paper prints none to compare with.")
    print(f"    - Specificity falls as activation weakens: {yn(all(a < b for a, b in zip(curve_f, curve_f[1:])))};"
          f" features more specific than neurons: {yn(all_f > all_n)}.")
    share = float((best_n <= 0.3).float().mean())
    print(f"    - Most features are not neurons (most-correlated neuron at 0.3 or less for 82%): {yn(share >= 0.5)} ({share:.0%}).")
    if share < 0.5:
        print("      In a 4-block model on a 512-word vocabulary many features are single-word detectors, and the earlier")
        print("      blocks' neurons often track the same words, so the correlations are higher than in Claude 3 Sonnet.")
    below = [n for n in SIZES if crossings[n][0] is not None and crossings[n][0] < crossings[n][1]]
    print(f"    - The 50% coverage crossing lies below 1 / alive features: for {len(below)} of 3 SAEs"
          f" ({'reproduced' if len(below) == 3 else 'partly reproduced' if below else 'NOT reproduced'}).")
    gain = [cells[4][0] - cells[0][0] for _, _, cells in steer_rows]
    moved = sum(g >= 0.1 for g in gain)
    verdict = "reproduced" if moved == len(gain) else "partly reproduced" if moved else "NOT reproduced"
    print(f"    - Clamping a feature at 10x moves the output toward its concept (mass up by 0.1 or more): for {moved} of"
          f" {len(gain)} features, {verdict}")
    print(f"      (mass change {', '.join(f'{g:+.2f}' for g in gain)}). A feature that needs about 100x is outside the range")
    print("      the paper found useful; there its model degenerates, here the output collapses onto the concept's successors.")
    print(f"    - Attribution tracks ablation much better than activation does: {yn(r_att > r_act + 0.2)}"
          f" ({r_att:.2f} against {r_act:.2f}).")
    print("    Not attempted: features of a production model (multilingual, multimodal and abstract features, the")
    print("    safety-relevant features), language-model explanations and scoring, and probe-versus-feature steering.")
    print(f"\n[done in {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()

