"""
Chronos: Learning the Language of Time Series — Experimental Study
==================================================================
Implements:
1. Chronos Tokenization (Mean Scaling + Uniform Quantization) vs. Standard Scaling,
   quantifying overflow and precision loss (Section 3.1 & 5.7).
2. KernelSynth (Algorithm 2): Gaussian Process synthetic time series generation
   via random kernel composition (+, x).
3. Mini-Chronos Transformer (Decoder-Only): Comparing standard Cross-Entropy (Eq. 2)
   vs. Distance-Aware Gaussian Label Smoothing (HL-Gauss, suggested in Sec. 3.2 & 5.7),
   evaluated with MASE and WQL (Section 5.4) via autoregressive probabilistic sampling.
"""

import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

OUT_DIR = "experiment_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


# ==============================================================================
# 1. CHRONOS TOKENIZATION (Section 3.1)
# ==============================================================================
class ChronosTokenizer:
    def __init__(self, num_bins=4094, low=-15.0, high=15.0, scaling="mean"):
        self.num_bins = num_bins
        self.low = low
        self.high = high
        self.scaling = scaling
        self.centers = np.linspace(low, high, num_bins)
        self.edges = 0.5 * (self.centers[:-1] + self.centers[1:])

    def scale(self, context, full_series=None):
        if full_series is None:
            full_series = context
        if self.scaling == "mean":
            m = 0.0
            s = np.mean(np.abs(context))
            s = max(s, 1e-8)
        elif self.scaling == "standard":
            m = np.mean(context)
            s = np.std(context)
            s = max(s, 1e-8)
        else:
            raise ValueError(f"Unknown scaling: {self.scaling}")
        return (full_series - m) / s, m, s

    def quantize(self, scaled_vals):
        # Returns token IDs in {0, ..., num_bins - 1}
        return np.digitize(scaled_vals, self.edges)

    def dequantize(self, token_ids):
        token_ids = np.clip(token_ids, 0, self.num_bins - 1)
        return self.centers[token_ids]

    def unscale(self, scaled_vals, m, s):
        return scaled_vals * s + m

    def roundtrip(self, context, full_series=None):
        if full_series is None:
            full_series = context
        scaled, m, s = self.scale(context, full_series)
        tokens = self.quantize(scaled)
        deq = self.dequantize(tokens)
        rec = self.unscale(deq, m, s)
        overflow_rate = np.mean((scaled < self.low) | (scaled > self.high))
        mae = np.mean(np.abs(full_series - rec))
        return rec, tokens, mae, overflow_rate


def run_tokenization_study():
    print("\n=== PART A: Tokenization Limits Study (Sec. 3.1 & 5.7) ===")
    tok_mean = ChronosTokenizer(num_bins=4094, scaling="mean")
    tok_std = ChronosTokenizer(num_bins=4094, scaling="standard")

    t = np.arange(120)
    mus = [0, 1, 10, 50, 100]
    sine_results = {"mu": mus, "mean_mae": [], "std_mae": []}
    for mu in mus:
        x = mu + np.sin(2 * np.pi * t / 24.0)
        _, _, mae_m, _ = tok_mean.roundtrip(x)
        _, _, mae_s, _ = tok_std.roundtrip(x)
        sine_results["mean_mae"].append(float(mae_m))
        sine_results["std_mae"].append(float(mae_s))
        print(f"  Shifted Sine (mu={mu:3d}): MeanScale MAE={mae_m:.5f} | StdScale MAE={mae_s:.5f}")

    periods = [5, 10, 15, 20, 30, 50]
    spike_results = {"n": periods, "mean_mae": [], "mean_overflow": [], "std_mae": [], "std_overflow": []}
    for n in periods:
        x = np.zeros(200)
        x[::n] = 1.0
        _, _, mae_m, ov_m = tok_mean.roundtrip(x)
        _, _, mae_s, ov_s = tok_std.roundtrip(x)
        spike_results["mean_mae"].append(float(mae_m))
        spike_results["mean_overflow"].append(float(ov_m))
        spike_results["std_mae"].append(float(mae_s))
        spike_results["std_overflow"].append(float(ov_s))
        print(f"  Sparse Spike (n={n:2d}): MeanScale MAE={mae_m:.4f} (ov={ov_m*100:.1f}%) | StdScale MAE={mae_s:.4f} (ov={ov_s*100:.1f}%)")

    # Plot Figure 1: Tokenization limitations
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

    # Panel 1: Shifted sine wave (mu=50)
    x_demo = 50.0 + np.sin(2 * np.pi * t[:48] / 24.0)
    rec_m, _, _, _ = tok_mean.roundtrip(50.0 + np.sin(2 * np.pi * t / 24.0))
    rec_s, _, _, _ = tok_std.roundtrip(50.0 + np.sin(2 * np.pi * t / 24.0))
    axes[0].plot(t[:48], x_demo, "k-", lw=1.8, label="Original ($\\mu=50$)")
    axes[0].step(t[:48], rec_m[:48], where="mid", color="#d62728", lw=1.4, label="Mean Scaling (staircase)")
    axes[0].plot(t[:48], rec_s[:48], "--", color="#1f77b4", lw=1.4, label="Standard Scaling")
    axes[0].set_title("Precision Loss on Shifted Sine ($\\mu=50$)")
    axes[0].set_xlabel("Time step $t$")
    axes[0].set_ylabel("Value")
    axes[0].legend(loc="upper right")

    # Panel 2: MAE vs mu
    axes[1].plot(mus, sine_results["mean_mae"], "o-", color="#d62728", lw=2, label="Mean Scaling (Chronos)")
    axes[1].plot(mus, sine_results["std_mae"], "s--", color="#1f77b4", lw=2, label="Standard Scaling")
    axes[1].set_title("Quantization MAE vs. Offset $\\mu$")
    axes[1].set_xlabel("Offset $\\mu$ in $x_t = \\mu + \\sin(\\omega t)$")
    axes[1].set_ylabel("Reconstruction MAE")
    axes[1].legend()

    # Panel 3: Sparse spikes overflow
    x_sp = np.zeros(100)
    x_sp[::25] = 1.0
    rec_sp_m, _, _, _ = tok_mean.roundtrip(x_sp)
    rec_sp_s, _, _, _ = tok_std.roundtrip(x_sp)
    axes[2].plot(np.arange(100), x_sp, "k-", lw=1.8, label="Original Spike ($n=25$)")
    axes[2].plot(np.arange(100), rec_sp_m, "o--", ms=3, color="#d62728", lw=1.4, label="Mean Scaling (clipped at $15s$)")
    axes[2].plot(np.arange(100), rec_sp_s, ":", color="#1f77b4", lw=1.6, label="Standard Scaling")
    axes[2].set_title("Overflow on Sparse Spikes ($n=25 > 15$)")
    axes[2].set_xlabel("Time step $t$")
    axes[2].set_ylabel("Value")
    axes[2].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig1_tokenization_limits.png"), dpi=200)
    plt.savefig(os.path.join(OUT_DIR, "fig1_tokenization_limits.pdf"))
    plt.close()
    return {"sine": sine_results, "spikes": spike_results}


# ==============================================================================
# 2. KERNELSYNTH (Algorithm 2, Appendix A)
# ==============================================================================
def sample_base_kernel(t1, t2, rng):
    diff = t1[:, None] - t2[None, :]
    sq_dist = diff ** 2
    k_type = rng.choice(["const", "white", "lin", "rbf", "rq", "per"])
    if k_type == "const":
        return np.ones_like(sq_dist), "Const"
    elif k_type == "white":
        sigma = rng.choice([0.05, 0.2])
        return sigma * np.eye(len(t1)), f"White({sigma})"
    elif k_type == "lin":
        sigma = rng.choice([0.0, 0.5, 1.5])
        return (sigma ** 2 + np.outer(t1, t2)) * 0.5, f"Lin({sigma})"
    elif k_type == "rbf":
        length = rng.choice([0.1, 0.25, 0.5])
        return np.exp(-sq_dist / (2.0 * length ** 2)), f"RBF({length})"
    elif k_type == "rq":
        alpha = rng.choice([0.2, 1.0, 5.0])
        return (1.0 + sq_dist / (2.0 * alpha)) ** (-alpha), f"RQ({alpha})"
    else:
        p = rng.choice([8, 12, 16, 24])
        idx_diff = (t1[:, None] - t2[None, :]) * 44.0
        return np.exp(-2.0 * (np.sin(np.pi * np.abs(idx_diff) / p) ** 2)), f"Per({p})"


def kernelsynth_generate(n_series, length=128, max_kernels=4, seed=42):
    rng = np.random.default_rng(seed)
    t = np.linspace(-1.0, 1.0, length)
    series_list = []
    formulas = []
    for _ in range(n_series):
        j = rng.integers(1, max_kernels + 1)
        K, name = sample_base_kernel(t, t, rng)
        expr = name
        for _ in range(1, j):
            K_next, name_next = sample_base_kernel(t, t, rng)
            op = rng.choice(["+", "*"])
            if op == "+":
                K = K + K_next
                expr = f"({expr}+{name_next})"
            else:
                K = K * K_next
                expr = f"({expr}*{name_next})"
        # Stabilize covariance for Cholesky
        K = K + 1e-4 * np.eye(length)
        try:
            L = np.linalg.cholesky(K)
            y = L @ rng.standard_normal(length)
        except np.linalg.LinAlgError:
            eigvals, eigvecs = np.linalg.eigh(K)
            eigvals = np.maximum(eigvals, 1e-5)
            y = (eigvecs * np.sqrt(eigvals)) @ rng.standard_normal(length)
        series_list.append(y)
        formulas.append(expr)
    return np.array(series_list, dtype=np.float32), formulas


# ==============================================================================
# 3. MINI-CHRONOS TRANSFORMER & EVALUATION METRICS (MASE, WQL)
# ==============================================================================
class MiniChronosTransformer(nn.Module):
    def __init__(self, vocab_size=128, d_model=64, nhead=4, num_layers=3, max_len=160, dropout=0.1):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model,
            dropout=dropout, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(decoder_layer, num_layers=num_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.token_emb.weight  # weight tying

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        x = self.token_emb(idx) + self.pos_emb(pos)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=idx.device)
        x = self.transformer(x, mask=causal_mask, is_causal=True)
        x = self.ln_f(x)
        return self.head(x)

    @torch.no_grad()
    def sample_forecast(self, context_tokens, horizon, num_samples=20, temperature=1.0):
        self.eval()
        B_ctx = context_tokens.shape[0]
        # Repeat for num_samples trajectories
        seq = context_tokens.repeat_interleave(num_samples, dim=0)
        for _ in range(horizon):
            logits = self(seq)[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            seq = torch.cat([seq, next_tok], dim=1)
        preds = seq[:, -horizon:].view(B_ctx, num_samples, horizon)
        return preds


def hl_gauss_targets(targets, num_bins, sigma_bins=1.5):
    """
    Distance-aware Gaussian Label Smoothing (HL-Gauss, Farebrother et al. 2024),
    explicitly suggested in Chronos Section 3.2 & 5.7.
    targets: (N,) integer bin indices in [0, num_bins-1]
    returns: (N, num_bins) soft probability distribution
    """
    bins = torch.arange(num_bins, device=targets.device, dtype=torch.float32).unsqueeze(0)
    t = targets.unsqueeze(1).float()
    logits = -0.5 * ((bins - t) / sigma_bins) ** 2
    return F.softmax(logits, dim=-1)


def compute_mase(y_true, y_pred_median, y_context, seasonality=1):
    # y_true: (N, H), y_pred_median: (N, H), y_context: (N, C)
    if seasonality >= y_context.shape[1]:
        seasonality = 1
    scale = np.mean(np.abs(y_context[:, seasonality:] - y_context[:, :-seasonality]), axis=1)
    scale = np.maximum(scale, 1e-6)
    mae = np.mean(np.abs(y_true - y_pred_median), axis=1)
    return float(np.mean(mae / scale))


def compute_wql(y_true, y_samples, quantiles=np.linspace(0.1, 0.9, 9)):
    # y_true: (N, H), y_samples: (N, S, H)
    denom = np.sum(np.abs(y_true)) + 1e-8
    wql_list = []
    for q in quantiles:
        q_hat = np.quantile(y_samples, q, axis=1)
        err = y_true - q_hat
        ql = 2.0 * np.sum(np.maximum(q * err, (q - 1.0) * err)) / denom
        wql_list.append(ql)
    return float(np.mean(wql_list))


def generate_ood_benchmark(n_per_type=40, length=128):
    """Out-of-distribution test suite: Sinusoid+Trend, AR(3), Damped Oscillator."""
    rng = np.random.default_rng(999)
    t = np.arange(length, dtype=np.float32)
    suites = {}

    # 1. Trend + Multi-seasonality (like AirPassengers / retail)
    s1 = []
    for _ in range(n_per_type):
        slope = rng.uniform(0.02, 0.06)
        p1 = rng.choice([12.0, 24.0])
        amp = rng.uniform(0.5, 1.5)
        phase = rng.uniform(0, 2 * np.pi)
        noise = rng.normal(0, 0.15, length)
        s1.append(1.0 + slope * t + amp * np.sin(2 * np.pi * t / p1 + phase) + noise)
    suites["Trend+Seasonal"] = np.array(s1, dtype=np.float32)

    # 2. Stationary AR(3) (tested in Chronos Sec 5.7)
    s2 = []
    for _ in range(n_per_type):
        x = np.zeros(length + 50)
        eps = rng.normal(0, 1.0, length + 50)
        for i in range(3, length + 50):
            x[i] = 0.55 * x[i - 1] - 0.25 * x[i - 2] + 0.15 * x[i - 3] + eps[i]
        s2.append(x[50:])
    suites["AR(3)"] = np.array(s2, dtype=np.float32)

    # 3. Damped Sinusoid
    s3 = []
    for _ in range(n_per_type):
        decay = rng.uniform(0.005, 0.02)
        freq = rng.uniform(12.0, 24.0)
        phase = rng.uniform(0, 2 * np.pi)
        s3.append(2.0 * np.exp(-decay * t) * np.cos(2 * np.pi * t / freq + phase) + rng.normal(0, 0.08, length))
    suites["DampedOsc"] = np.array(s3, dtype=np.float32)

    return suites


def generate_tsmixup_like_corpus(n_series, length=88, seed=77):
    """Generates diverse trend+seasonal+AR base series + TSMixup combinations (Algo 1)."""
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float32)
    base = []
    for _ in range(n_series):
        kind = rng.choice(["trend_seas", "ar", "damped", "multi_sin"])
        if kind == "trend_seas":
            slope = rng.uniform(-0.04, 0.08)
            p = rng.uniform(8.0, 24.0)
            amp = rng.uniform(0.6, 2.0)
            ph = rng.uniform(0, 2 * np.pi)
            y = 1.0 + slope * t + amp * np.sin(2 * np.pi * t / p + ph) + rng.normal(0, 0.12, length)
        elif kind == "ar":
            phi1 = rng.uniform(0.3, 0.7)
            phi2 = rng.uniform(-0.35, 0.15)
            y = np.zeros(length + 30)
            eps = rng.normal(0, 0.8, length + 30)
            for i in range(2, length + 30):
                y[i] = phi1 * y[i - 1] + phi2 * y[i - 2] + eps[i]
            y = y[30:]
        elif kind == "damped":
            dec = rng.uniform(0.005, 0.025)
            p = rng.uniform(8.0, 20.0)
            ph = rng.uniform(0, 2 * np.pi)
            y = 2.0 * np.exp(-dec * t) * np.cos(2 * np.pi * t / p + ph) + rng.normal(0, 0.08, length)
        else:
            p1, p2 = rng.uniform(6.0, 14.0), rng.uniform(16.0, 32.0)
            y = np.sin(2 * np.pi * t / p1) + 0.6 * np.cos(2 * np.pi * t / p2 + rng.uniform(0, 3)) + rng.normal(0, 0.1, length)
        base.append(y.astype(np.float32))
    base = np.array(base)
    # Apply TSMixup (convex combination of k=1..3 scaled series, 50% pure)
    mixed = []
    for _ in range(n_series):
        k = 1 if rng.random() < 0.5 else rng.integers(2, 4)
        idx = rng.integers(0, n_series, size=k)
        w = rng.dirichlet(np.full(k, 1.5))
        comb = np.zeros(length, dtype=np.float32)
        for wi, ii in zip(w, idx):
            s = max(np.mean(np.abs(base[ii])), 1e-6)
            comb += wi * (base[ii] / s)
        mixed.append(comb)
    return np.array(mixed, dtype=np.float32)


def run_training_and_eval():
    print("\n=== PART B: KernelSynth + TSMixup + Mini-Chronos (CE vs. HL-Gauss) ===")
    CONTEXT_LEN = 64
    HORIZON = 24
    TOTAL_LEN = CONTEXT_LEN + HORIZON
    VOCAB_SIZE = 256

    tok = ChronosTokenizer(num_bins=VOCAB_SIZE, low=-8.0, high=8.0, scaling="mean")

    print("Generating KernelSynth + TSMixup training (1600) and test (40) series...")
    t0 = time.time()
    ks_train, train_formulas = kernelsynth_generate(600, length=TOTAL_LEN, max_kernels=4, seed=42)
    mix_train = generate_tsmixup_like_corpus(1000, length=TOTAL_LEN, seed=77)
    train_raw = np.concatenate([ks_train, mix_train], axis=0)
    test_ks_raw, _ = kernelsynth_generate(40, length=TOTAL_LEN, max_kernels=4, seed=123)
    print(f"  Generated in {time.time() - t0:.2f}s")

    # Plot Figure 2: KernelSynth samples
    fig, axes = plt.subplots(2, 3, figsize=(12, 4.8))
    for i, ax in enumerate(axes.flat):
        ax.plot(ks_train[i], color="#1f77b4", lw=1.4)
        ax.set_title(f"Sample {i+1}: {train_formulas[i]}", fontsize=8.5)
        ax.axvline(CONTEXT_LEN, color="gray", ls="--", lw=1)
    fig.suptitle("KernelSynth (Algorithm 2): Synthetic GP Time Series", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_kernelsynth_samples.png"), dpi=200)
    plt.savefig(os.path.join(OUT_DIR, "fig2_kernelsynth_samples.pdf"))
    plt.close()

    # Tokenize training data using context mean scaling
    train_tokens = []
    for y in train_raw:
        scaled, _, _ = tok.scale(y[:CONTEXT_LEN], y)
        tokens = tok.quantize(scaled)
        train_tokens.append(tokens)
    train_tokens = torch.tensor(np.array(train_tokens), dtype=torch.long)

    dataset = TensorDataset(train_tokens[:, :-1], train_tokens[:, 1:])
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    def train_model(loss_type="ce", epochs=20):
        torch.manual_seed(SEED)
        model = MiniChronosTransformer(vocab_size=VOCAB_SIZE, d_model=64, nhead=4, num_layers=3, max_len=TOTAL_LEN)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_hist = []
        t_start = time.time()
        for ep in range(epochs):
            model.train()
            ep_loss = 0.0
            for xb, yb in loader:
                logits = model(xb)
                logits_flat = logits.reshape(-1, VOCAB_SIZE)
                yb_flat = yb.reshape(-1)
                if loss_type == "ce":
                    loss = F.cross_entropy(logits_flat, yb_flat)
                elif loss_type == "hl_gauss":
                    soft_tgt = hl_gauss_targets(yb_flat, VOCAB_SIZE, sigma_bins=0.75)
                    log_probs = F.log_softmax(logits_flat, dim=-1)
                    loss = -(soft_tgt * log_probs).sum(dim=-1).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += loss.item() * xb.size(0)
            sched.step()
            loss_hist.append(ep_loss / len(dataset))
        elapsed = time.time() - t_start
        print(f"  Trained [{loss_type}] in {elapsed:.1f}s | Final loss: {loss_hist[-1]:.4f}")
        return model, loss_hist

    print("Training Mini-Chronos (Standard Cross-Entropy)...")
    model_ce, loss_ce = train_model("ce", epochs=20)
    print("Training Mini-Chronos (HL-Gauss Distance-Aware)...")
    model_hl, loss_hl = train_model("hl_gauss", epochs=20)

    # Evaluate on KernelSynth test + OOD benchmarks
    ood_suites = generate_ood_benchmark(n_per_type=25, length=TOTAL_LEN)
    all_suites = {"KernelSynth (In-Dist)": test_ks_raw, **ood_suites}

    eval_summary = {}
    sample_forecasts_cache = {}

    for name, raw_arr in all_suites.items():
        ctx = raw_arr[:, :CONTEXT_LEN]
        fut = raw_arr[:, CONTEXT_LEN:]

        # Scale & tokenize context
        ctx_tokens = []
        scales = []
        for c in ctx:
            sc, m, s = tok.scale(c, c)
            ctx_tokens.append(tok.quantize(sc))
            scales.append((m, s))
        ctx_tensor = torch.tensor(np.array(ctx_tokens), dtype=torch.long)

        # Seasonal Naive baseline (seasonality=12 or 1)
        seas = 12 if "Trend+Seasonal" in name else 1
        naive_pred = np.repeat(ctx[:, -1:], HORIZON, axis=1)
        mase_naive = compute_mase(fut, naive_pred, ctx, seasonality=seas)

        res_suite = {"Naive_MASE": mase_naive}
        for label, mdl in [("Chronos-CE", model_ce), ("Chronos-HLGauss", model_hl)]:
            torch.manual_seed(SEED)
            pred_tok = mdl.sample_forecast(ctx_tensor, HORIZON, num_samples=20, temperature=0.5).numpy()
            pred_vals = np.zeros_like(pred_tok, dtype=np.float32)
            for i in range(len(raw_arr)):
                m, s = scales[i]
                pred_vals[i] = tok.unscale(tok.dequantize(pred_tok[i]), m, s)
            med = np.median(pred_vals, axis=1)
            mase = compute_mase(fut, med, ctx, seasonality=seas)
            wql = compute_wql(fut, pred_vals)
            res_suite[f"{label}_MASE"] = mase
            res_suite[f"{label}_WQL"] = wql
            if name in ["Trend+Seasonal", "DampedOsc", "AR(3)"]:
                sample_forecasts_cache[(name, label)] = (ctx[0], fut[0], pred_vals[0])

        eval_summary[name] = res_suite
        print(f"  [{name}] Naive MASE={mase_naive:.3f} | "
              f"CE: MASE={res_suite['Chronos-CE_MASE']:.3f}, WQL={res_suite['Chronos-CE_WQL']:.3f} | "
              f"HL-Gauss: MASE={res_suite['Chronos-HLGauss_MASE']:.3f}, WQL={res_suite['Chronos-HLGauss_WQL']:.3f}")

    # Plot Figure 3: Metrics comparison (CE vs HL-Gauss) — excluding KernelSynth so OOD scales remain clear
    suite_names = [n for n in all_suites.keys() if n != "KernelSynth (In-Dist)"]
    ce_mase = [eval_summary[n]["Chronos-CE_MASE"] for n in suite_names]
    hl_mase = [eval_summary[n]["Chronos-HLGauss_MASE"] for n in suite_names]
    nv_mase = [eval_summary[n]["Naive_MASE"] for n in suite_names]
    ce_wql = [eval_summary[n]["Chronos-CE_WQL"] for n in suite_names]
    hl_wql = [eval_summary[n]["Chronos-HLGauss_WQL"] for n in suite_names]

    x = np.arange(len(suite_names))
    w = 0.26
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    axes[0].bar(x - w, nv_mase, width=w, color="#7f7f7f", label="Naive Baseline")
    axes[0].bar(x, ce_mase, width=w, color="#1f77b4", label="Mini-Chronos (CE)")
    axes[0].bar(x + w, hl_mase, width=w, color="#2ca02c", label="Mini-Chronos (HL-Gauss)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(suite_names, rotation=15, ha="right")
    axes[0].set_ylabel("MASE (lower is better)")
    axes[0].set_title("Point Forecast Accuracy (MASE)")
    axes[0].legend()

    w2 = 0.34
    axes[1].bar(x - w2/2, ce_wql, width=w2, color="#1f77b4", label="Mini-Chronos (CE)")
    axes[1].bar(x + w2/2, hl_wql, width=w2, color="#2ca02c", label="Mini-Chronos (HL-Gauss)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(suite_names, rotation=15, ha="right")
    axes[1].set_ylabel("WQL (lower is better)")
    axes[1].set_title("Probabilistic Forecast Quality (WQL)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig3_ce_vs_hlgauss_metrics.png"), dpi=200)
    plt.savefig(os.path.join(OUT_DIR, "fig3_ce_vs_hlgauss_metrics.pdf"))
    plt.close()

    # Plot Figure 4: Qualitative probabilistic forecasts
    fig, axes = plt.subplots(3, 2, figsize=(12, 7.5), sharex=True)
    plot_suites = ["Trend+Seasonal", "DampedOsc", "AR(3)"]
    for r, sname in enumerate(plot_suites):
        for c, mdl_lbl in enumerate(["Chronos-CE", "Chronos-HLGauss"]):
            ax = axes[r, c]
            ctx0, fut0, preds0 = sample_forecasts_cache[(sname, mdl_lbl)]
            t_ctx = np.arange(CONTEXT_LEN)
            t_fut = np.arange(CONTEXT_LEN, TOTAL_LEN)
            q10, q50, q90 = np.quantile(preds0, [0.1, 0.5, 0.9], axis=0)
            ax.plot(t_ctx[-48:], ctx0[-48:], "k-", lw=1.4, label="History")
            ax.plot(t_fut, fut0, "k:", lw=1.6, label="Ground Truth")
            col = "#1f77b4" if mdl_lbl == "Chronos-CE" else "#2ca02c"
            ax.plot(t_fut, q50, color=col, lw=2.0, label="Median Forecast")
            ax.fill_between(t_fut, q10, q90, color=col, alpha=0.25, label="80% Pred. Interval")
            ax.axvline(CONTEXT_LEN, color="gray", ls="--", lw=0.8)
            ax.set_title(f"{sname} — {mdl_lbl}")
            if r == 0 and c == 0:
                ax.legend(loc="upper left", fontsize=7.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig4_forecast_examples.png"), dpi=200)
    plt.savefig(os.path.join(OUT_DIR, "fig4_forecast_examples.pdf"))
    plt.close()

    return {"loss_ce": loss_ce, "loss_hl": loss_hl, "eval": eval_summary}


if __name__ == "__main__":
    tok_res = run_tokenization_study()
    train_res = run_training_and_eval()
    summary = {"tokenization": tok_res, "training_eval": train_res}
    with open(os.path.join(OUT_DIR, "results_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nAll outputs saved to {OUT_DIR}/")
