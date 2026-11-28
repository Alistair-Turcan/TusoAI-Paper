def embed(adata_rna, adata_adt, batch_key="batch", seed=0):
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    import scanpy as sc
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    try:
        torch.cuda.manual_seed_all(int(seed))
    except Exception:
        pass
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass

    device = "cuda" if torch.cuda.is_available() else "cpu"

    LATENT = 28
    N_HVG = 3000
    HIDDEN = 448
    ENC_DROP = 0.12
    DEC_DROP = 0.10
    EPOCHS = 160
    LR = 7e-4
    KL_W_MAX = 2.0e-2
    BATCH_SIZE = 384
    RNA_W = 1.0
    ADT_W = 0.7
    ALIGN_W = 0.18
    PATIENCE = 24
    WARMUP_EPOCHS = 40

    rna = adata_rna.copy()
    adt = adata_adt.copy()

    rna.layers["counts"] = rna.X.copy()
    try:
        sc.pp.highly_variable_genes(
            rna,
            n_top_genes=min(N_HVG, rna.n_vars),
            flavor="seurat_v3",
            batch_key=batch_key,
            layer="counts",
            subset=True,
        )
    except Exception:
        sc.pp.highly_variable_genes(
            rna,
            n_top_genes=min(N_HVG, rna.n_vars),
            flavor="seurat_v3",
            layer="counts",
            subset=True,
        )

    counts = rna.layers["counts"]
    if sp.issparse(counts):
        X_counts = counts.toarray().astype(np.float32)
    else:
        X_counts = np.asarray(counts, dtype=np.float32)
    X_counts = np.clip(X_counts, 0.0, None)

    libsize = X_counts.sum(axis=1, keepdims=True).astype(np.float32)
    libsize = np.clip(libsize, 1.0, None)
    log_lib = np.log(libsize + 1e-8).astype(np.float32)

    X_rna = np.log1p(X_counts / libsize * 1e4).astype(np.float32)
    rna_mean = X_rna.mean(axis=0, keepdims=True)
    rna_std = X_rna.std(axis=0, keepdims=True)
    X_rna = (X_rna - rna_mean) / (rna_std + 1e-6)
    X_rna = np.nan_to_num(X_rna, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    A = adt.X.toarray() if hasattr(adt.X, "toarray") else np.asarray(adt.X)
    A = np.asarray(A, dtype=np.float32)
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    A = np.log1p(np.maximum(A, 0.0))
    A = A - A.mean(axis=1, keepdims=True)
    adt_mean = A.mean(axis=0, keepdims=True)
    adt_std = A.std(axis=0, keepdims=True)
    X_adt = (A - adt_mean) / (adt_std + 1e-6)
    X_adt = np.nan_to_num(X_adt, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    b = pd.Categorical(list(rna.obs[batch_key]))
    nb = len(b.categories)
    B = np.eye(nb, dtype=np.float32)[b.codes]
    batch_ids = b.codes.astype(np.int64)

    xr = torch.tensor(X_rna, device=device, dtype=torch.float32)
    xa = torch.tensor(X_adt, device=device, dtype=torch.float32)
    xcount = torch.tensor(X_counts, device=device, dtype=torch.float32)
    xlib = torch.tensor(log_lib, device=device, dtype=torch.float32)
    bb = torch.tensor(B, device=device, dtype=torch.float32)

    n, dr = xr.shape
    da = xa.shape[1]

    class MLP(nn.Module):
        def __init__(self, inp, out, hidden=HIDDEN, drop=ENC_DROP):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(inp, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(hidden, out),
            )

        def forward(self, x):
            return self.net(x)

    class MMVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc_r = MLP(dr, HIDDEN, drop=ENC_DROP)
            self.enc_a = MLP(da, HIDDEN, drop=ENC_DROP)
            self.enc_b = nn.Sequential(
                nn.Linear(nb, 32),
                nn.GELU(),
                nn.Linear(32, 32),
                nn.GELU(),
            )
            self.fuse = nn.Sequential(
                nn.Linear(HIDDEN * 2 + 32, HIDDEN * 2),
                nn.LayerNorm(HIDDEN * 2),
                nn.GELU(),
                nn.Dropout(ENC_DROP),
                nn.Linear(HIDDEN * 2, HIDDEN),
                nn.LayerNorm(HIDDEN),
                nn.GELU(),
            )
            self.to_mu = nn.Linear(HIDDEN, LATENT)
            self.to_lv = nn.Linear(HIDDEN, LATENT)
            self.dec_r = nn.Sequential(
                nn.Linear(LATENT + nb, HIDDEN),
                nn.LayerNorm(HIDDEN),
                nn.GELU(),
                nn.Dropout(DEC_DROP),
                nn.Linear(HIDDEN, HIDDEN),
                nn.LayerNorm(HIDDEN),
                nn.GELU(),
                nn.Linear(HIDDEN, dr),
            )
            self.dec_adt = nn.Sequential(
                nn.Linear(LATENT + nb, HIDDEN),
                nn.LayerNorm(HIDDEN),
                nn.GELU(),
                nn.Dropout(DEC_DROP),
                nn.Linear(HIDDEN, HIDDEN),
                nn.LayerNorm(HIDDEN),
                nn.GELU(),
                nn.Linear(HIDDEN, da),
            )
            self.theta_raw = nn.Parameter(torch.zeros(dr))

        def encode(self, r, a, bcov):
            h = torch.cat([self.enc_r(r), self.enc_a(a), self.enc_b(bcov)], dim=1)
            h = self.fuse(h)
            mu = self.to_mu(h)
            lv = self.to_lv(h).clamp(-6.0, 4.0)
            return mu, lv

        def reparam(self, mu, lv):
            std = torch.exp(0.5 * lv)
            return mu + std * torch.randn_like(std)

        def decode(self, z, bcov):
            zc = torch.cat([z, bcov], dim=1)
            r_dec = self.dec_r(zc)
            a_dec = self.dec_adt(zc)
            return r_dec, a_dec

        def forward(self, r, a, bcov):
            mu, lv = self.encode(r, a, bcov)
            z = self.reparam(mu, lv)
            r_dec, a_dec = self.decode(z, bcov)
            return r_dec, a_dec, mu, lv, z

    def nb_nll(x, logits, log_lib_local, theta_raw):
        mu = torch.exp(logits + log_lib_local) + 1e-8
        theta = F.softplus(theta_raw).unsqueeze(0) + 1e-4
        log_theta_mu = torch.log(theta + mu)
        nll = (
            torch.lgamma(theta + x)
            - torch.lgamma(theta)
            - torch.lgamma(x + 1.0)
            + theta * (torch.log(theta + 1e-8) - log_theta_mu)
            + x * (torch.log(mu + 1e-8) - log_theta_mu)
        )
        return (-nll.sum(1)).mean()

    def latent_mmd(z, batch_onehot):
        if z.shape[0] < 4:
            return z.new_tensor(0.0)
        batches = batch_onehot.argmax(1)
        uniq = torch.unique(batches)
        if uniq.numel() < 2:
            return z.new_tensor(0.0)
        means = []
        for u in uniq:
            sel = z[batches == u]
            if sel.shape[0] > 1:
                means.append(sel.mean(0, keepdim=True))
        if len(means) < 2:
            return z.new_tensor(0.0)
        means = torch.cat(means, dim=0)
        grand = means.mean(0, keepdim=True)
        return ((means - grand) ** 2).sum(1).mean()

    model = MMVAE().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    bs = min(BATCH_SIZE, n)
    batch_groups = [np.where(batch_ids == i)[0] for i in range(nb)]
    max_group = max(len(g) for g in batch_groups) if batch_groups else n
    balanced_idx = []
    for g in batch_groups:
        if len(g) == 0:
            continue
        reps = int(np.ceil(max_group / len(g)))
        balanced_idx.append(np.tile(g, reps)[:max_group])
    balanced_idx = np.concatenate(balanced_idx) if len(balanced_idx) > 0 else np.arange(n)

    best = None
    best_loss = float("inf")
    bad = 0

    for ep in range(EPOCHS):
        kl_w = KL_W_MAX * min(1.0, (ep + 1) / float(WARMUP_EPOCHS))
        align_w = ALIGN_W * min(1.0, (ep + 1) / float(WARMUP_EPOCHS))
        perm = np.random.permutation(balanced_idx)
        ep_loss = 0.0
        n_seen = 0

        for s in range(0, len(perm), bs):
            j = perm[s : s + bs]
            jt = torch.tensor(j, device=device, dtype=torch.long)
            r = xr[jt]
            a = xa[jt]
            bc = bb[jt]
            xc = xcount[jt]
            ll = xlib[jt]

            r_dec, a_dec, mu, lv, z = model(r, a, bc)

            rec_r = nb_nll(xc, r_dec, ll, model.theta_raw)
            rec_a = F.mse_loss(a_dec, a)
            kld = (-0.5 * (1.0 + lv - mu.pow(2) - lv.exp()).sum(1)).mean()
            align = latent_mmd(mu, bc) + 0.5 * latent_mmd(z, bc)

            loss = RNA_W * rec_r + ADT_W * rec_a + kl_w * kld + align_w * align

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            bs_cur = len(j)
            ep_loss += float(loss.item()) * bs_cur
            n_seen += bs_cur

        ep_loss /= max(1, n_seen)

        if not np.isfinite(ep_loss):
            break

        if ep_loss + 1e-6 < best_loss:
            best_loss = ep_loss
            bad = 0
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1

        if bad >= PATIENCE:
            break

    if best is not None:
        model.load_state_dict(best)

    model.eval()
    with torch.no_grad():
        mu, lv = model.encode(xr, xa, bb)
        emb = mu.cpu().numpy().astype(np.float64)

    emb = np.asarray(emb, dtype=np.float64)
    bad_mask = ~np.isfinite(emb)
    if np.any(bad_mask):
        emb[bad_mask] = 0.0
    return emb
