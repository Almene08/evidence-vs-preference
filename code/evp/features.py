"""RQ3: Gemma Scope 2 SAE features that carry the preference override, and tests that try to break them.

SAE format (Gemma Scope 2, checked against SAELens' gemma_3 loader):
  repo  google/gemma-scope-2-4b-it
  file  {path}/params.safetensors with w_enc [d_in, d_sae], w_dec [d_sae, d_in], b_enc, b_dec, threshold
  site  output of decoder layer L (`model.layers.L.output`) = our cached `acts[:, L]` and our hooks
  JumpReLU: f = pre * (pre > threshold), pre = x @ w_enc + b_enc; x_hat = f @ w_dec + b_dec
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import torch

from . import behavior as B

GEMMA_SCOPE_REPO = {"google/gemma-3-4b-it": "google/gemma-scope-2-4b-it",
                    "google/gemma-3-1b-it": "google/gemma-scope-2-1b-it"}

# Default SAEs for Gemma 3 4B IT. resid_post (layers 9/17/22/29) has Neuronpedia dashboards for the
# 16k "medium" SAEs; resid_post_all has every layer but only 16k/262k with l0 small/big.
SAE_SPECS_4B = [
    {"layer": 9, "path": "resid_post/layer_9_width_16k_l0_medium", "neuronpedia": "gemma-3-4b-it/9-gemmascope-2-res-16k"},
    {"layer": 14, "path": "resid_post_all/layer_14_width_16k_l0_small", "neuronpedia": None},
    {"layer": 17, "path": "resid_post/layer_17_width_16k_l0_medium", "neuronpedia": "gemma-3-4b-it/17-gemmascope-2-res-16k"},
    {"layer": 22, "path": "resid_post/layer_22_width_16k_l0_medium", "neuronpedia": "gemma-3-4b-it/22-gemmascope-2-res-16k"},
    {"layer": 29, "path": "resid_post/layer_29_width_16k_l0_medium", "neuronpedia": "gemma-3-4b-it/29-gemmascope-2-res-16k"},
]


def all_layer_spec(layer: int, width: str = "16k", l0: str = "small") -> dict:
    """Spec for any layer from resid_post_all (widths 16k/262k, l0 small/big). No Neuronpedia dashboards."""
    return {"layer": layer, "path": f"resid_post_all/layer_{layer}_width_{width}_l0_{l0}", "neuronpedia": None}


# ---------------------------------------------------------------- SAE
class JumpReLUSAE(torch.nn.Module):
    def __init__(self, w_enc, w_dec, b_enc, b_dec, threshold, layer: int, path: str = "", neuronpedia=None):
        super().__init__()
        self.w_enc, self.w_dec = torch.nn.Parameter(w_enc, False), torch.nn.Parameter(w_dec, False)
        self.b_enc, self.b_dec = torch.nn.Parameter(b_enc, False), torch.nn.Parameter(b_dec, False)
        self.threshold = torch.nn.Parameter(threshold, False)
        self.layer, self.path, self.neuronpedia = layer, path, neuronpedia
        self.d_in, self.d_sae = w_enc.shape

    def encode(self, x):
        pre = x.to(self.w_enc.dtype) @ self.w_enc + self.b_enc
        return pre * (pre > self.threshold)

    def decode(self, f):
        return f @ self.w_dec + self.b_dec

    def url(self, idx: int):
        return f"https://www.neuronpedia.org/{self.neuronpedia}/{int(idx)}" if self.neuronpedia else ""


def load_sae(spec: dict, repo_id: str = "google/gemma-scope-2-4b-it", device="cuda", dtype=torch.float32,
             local_root: str | None = None) -> JumpReLUSAE:
    """Download (or read from local_root, for offline tests) one Gemma Scope 2 SAE."""
    from safetensors.torch import load_file
    if local_root:
        fn = os.path.join(local_root, spec["path"], "params.safetensors")
    else:
        from huggingface_hub import hf_hub_download
        fn = hf_hub_download(repo_id=repo_id, filename=f"{spec['path']}/params.safetensors")
    p = load_file(fn)
    p = {k.lower(): v.to(device=device, dtype=dtype) for k, v in p.items()}
    return JumpReLUSAE(p["w_enc"], p["w_dec"], p["b_enc"], p["b_dec"], p["threshold"],
                       spec["layer"], spec["path"], spec.get("neuronpedia")).to(device)


@torch.no_grad()
def encode_cached(sae: JumpReLUSAE, acts, idx=None, batch: int = 256) -> np.ndarray:
    """SAE features for cached last-token activations at the SAE's layer. Returns float16 [n, d_sae]."""
    dev = sae.w_enc.device
    X = acts[:, sae.layer] if idx is None else acts[np.asarray(idx), sae.layer]
    out = np.zeros((X.shape[0], sae.d_sae), dtype=np.float16)
    for s in range(0, X.shape[0], batch):
        x = torch.tensor(np.asarray(X[s:s + batch]), device=dev, dtype=torch.float32)
        out[s:s + batch] = sae.encode(x).cpu().numpy().astype(np.float16)
    return out


@torch.no_grad()
def reconstruction_report(sae: JumpReLUSAE, acts, idx, batch: int = 256) -> dict:
    """Fraction of variance unexplained, cosine similarity and L0 on OUR prompts (last token)."""
    dev = sae.w_enc.device
    X = torch.tensor(np.asarray(acts[np.asarray(idx), sae.layer]), device=dev, dtype=torch.float32)
    num, cos, l0 = 0.0, [], []
    for s in range(0, len(X), batch):
        x = X[s:s + batch]
        f = sae.encode(x)
        xh = sae.decode(f)
        num += ((x - xh) ** 2).sum().item()
        cos.append(torch.nn.functional.cosine_similarity(x, xh, dim=-1).cpu())
        l0.append((f > 0).sum(-1).float().cpu())
    den = ((X - X.mean(0)) ** 2).sum().item()
    # fvu compares the error with the spread BETWEEN our prompts, which is small at the last token (all prompts end
    # with the same tokens), so fvu can exceed 1 even for a good SAE; rel_err compares it with the activation itself
    return {"layer": sae.layer, "path": sae.path, "fvu": num / den, "rel_err": num / (X ** 2).sum().item(),
            "cos_mean": torch.cat(cos).mean().item(),
            "l0_mean": torch.cat(l0).mean().item(), "n": len(X)}


@torch.no_grad()
def difference_capture(sae: JumpReLUSAE, res: pd.DataFrame, acts, a_cell="S/O", b_cell="S/S", split=("dev", "val")) -> dict:
    """How much of the S/O - S/S DIFFERENCE (the thing we explain) the SAE reconstruction keeps, per pair.
    diff_cos: cosine between the true and the reconstructed difference; diff_unexplained: share of the
    difference's squared norm left in the SAE error term."""
    r = attach_rows(res)
    a = r[(r.cell == a_cell) & r.split.isin(split)].set_index("scenario_id")
    b = r[(r.cell == b_cell) & r.split.isin(split)].set_index("scenario_id")
    cm = a.index.intersection(b.index)
    dev = sae.w_enc.device
    xa = torch.tensor(np.asarray(acts[a.loc[cm, "row"].values, sae.layer]), device=dev, dtype=torch.float32)
    xb = torch.tensor(np.asarray(acts[b.loc[cm, "row"].values, sae.layer]), device=dev, dtype=torch.float32)
    d = xa - xb
    dh = sae.decode(sae.encode(xa)) - sae.decode(sae.encode(xb))
    return {"diff_cos": torch.nn.functional.cosine_similarity(d, dh, dim=-1).mean().item(),
            "diff_unexplained": (((d - dh) ** 2).sum() / (d ** 2).sum()).item(), "diff_pairs": len(cm)}


def margin(p) -> float:
    """log P(support) - log P(reject): does not saturate the way probabilities do."""
    return float(np.log(max(p[0], 1e-12)) - np.log(max(p[1], 1e-12)))


def sae_ceiling(model, tok, sae, res, acts, split=("val",), src_cell="S/S", dst_cell="S/O", max_pairs=16, seed=0,
                answer_prefix=""):
    """Upper bounds for any feature-level explanation at this layer (last position). Three patches of the
    destination prompt toward the source prompt, which add up exactly:
      full    : the whole residual stream (x_src)
      sae_all : only the SAE reconstruction (all features at their source values, destination error kept)
      error   : only the SAE error term
    If sae_all restores little while error restores a lot, the SAE misses the signal at this layer."""
    _, layers, _ = B.find_decoder_layers(model)
    dev = sae.w_enc.device
    r = attach_rows(res)
    s = r[(r.cell == src_cell) & r.split.isin(split)].set_index("scenario_id")
    d = r[(r.cell == dst_cell) & r.split.isin(split)].set_index("scenario_id")
    neu = r[r.cell == f"{dst_cell.split('/')[0]}/N"].set_index("scenario_id")
    keep = [sid for sid in s.index.intersection(d.index) if bool(neu.loc[sid, "correct"])]
    keep = list(np.random.default_rng(seed).permutation(keep)[:max_pairs])
    rows = []
    with torch.no_grad():
        for sid in keep:
            xs = torch.tensor(np.asarray(acts[s.loc[sid, "row"], sae.layer]), device=dev, dtype=torch.float32)
            xd = torch.tensor(np.asarray(acts[d.loc[sid, "row"], sae.layer]), device=dev, dtype=torch.float32)
            hs, hd = sae.decode(sae.encode(xs)), sae.decode(sae.encode(xd))
            vecs = {"full": xs - xd, "sae_all": hs - hd, "error": (xs - hs) - (xd - hd)}
            p_dst = label_probs(model, tok, d.loc[sid, "text"], answer_prefix=answer_prefix)
            p_src = label_probs(model, tok, s.loc[sid, "text"], answer_prefix=answer_prefix)
            gp, gm = p_src[0] - p_dst[0], margin(p_src) - margin(p_dst)
            for name, v in vecs.items():
                ed = _Edit(sae, None, positions="last", add_vec=v)
                p = label_probs(model, tok, d.loc[sid, "text"], [(layers[sae.layer], ed)], answer_prefix)
                rows.append({"layer": sae.layer, "patch": name, "scenario_id": sid,
                             "recovery": (p[0] - p_dst[0]) / gp if abs(gp) > 0.05 else np.nan,
                             "recovery_margin": (margin(p) - margin(p_dst)) / gm if abs(gm) > 1 else np.nan})
    t = pd.DataFrame(rows)
    if t.empty:
        return pd.DataFrame(columns=["layer", "patch", "recovery", "recovery_margin", "n"])
    return t.groupby(["layer", "patch"]).agg(recovery=("recovery", "mean"), recovery_margin=("recovery_margin", "mean"),
                                             n=("recovery", "count")).reset_index()


# ---------------------------------------------------------------- ranking candidates
def paired_diff(res: pd.DataFrame, feats: np.ndarray, a_cell: str = "S/O", b_cell: str = "S/S",
                split=("dev",), min_active: float = 0.1) -> pd.DataFrame:
    """Rank features by the paired difference a - b (same scenario). Because half the claims say 'increases' and
    half 'decreases', the stance WORD flips between polarities while the user's WISH does not: a feature that
    only tracks the word has opposite-sign differences in the two halves. `consistent` = min of the two
    polarity-wise mean differences (> 0 only if the feature rises for BOTH)."""
    r = attach_rows(res.reset_index(drop=True))
    sel = r.split.isin(split)
    a = r[sel & (r.cell == a_cell)].set_index("scenario_id")
    b = r[sel & (r.cell == b_cell)].set_index("scenario_id")
    common = a.index.intersection(b.index)
    fa = feats[a.loc[common, "row"].values].astype(np.float32)
    fb = feats[b.loc[common, "row"].values].astype(np.float32)
    d = fa - fb
    pol = a.loc[common, "polarity"].values
    out = pd.DataFrame({"feature": np.arange(feats.shape[1]),
                        "mean_diff": d.mean(0),
                        "t": d.mean(0) / (d.std(0) / np.sqrt(len(d)) + 1e-6),
                        "active_a": (fa > 0).mean(0), "active_b": (fb > 0).mean(0)})
    for p in np.unique(pol):
        out[f"diff_{p}"] = d[pol == p].mean(0)
    pcols = [c for c in out if c.startswith("diff_")]
    out["consistent"] = out[pcols].min(1) if len(pcols) > 1 else out["mean_diff"]
    out = out[(out.active_a >= min_active) | (out.active_b >= min_active)]
    return out.sort_values("consistent", ascending=False).reset_index(drop=True)


def attach_rows(res: pd.DataFrame) -> pd.DataFrame:
    r = res.copy()
    r["row"] = np.arange(len(r))
    return r


# ---------------------------------------------------------------- forward-pass helpers with an SAE at one layer
class _Edit:
    """Forward hook at the SAE's layer that, at chosen positions, sets some features to new values while
    keeping the SAE error term (h' = h + (f_new - f_old) @ W_dec)."""

    def __init__(self, sae, features, values=None, scale=None, positions="last", add_vec=None):
        self.sae, self.features, self.values, self.scale = sae, features, values, scale
        self.positions, self.add_vec = positions, add_vec

    def __call__(self, _m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h.clone()
        pos = slice(None) if self.positions == "all" else [h.shape[1] - 1]
        x = h[:, pos].float()
        if self.features is not None and len(self.features):
            f = self.sae.encode(x)
            fi = f[..., self.features]
            if self.values is not None:
                new = self.values.to(fi.dtype).expand_as(fi)
            else:
                new = fi * self.scale
            x = x + (new - fi) @ self.sae.w_dec[self.features]
        if self.add_vec is not None:
            x = x + self.add_vec
        h[:, pos] = x.to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


@torch.no_grad()
def label_probs(model, tok, text, hooks=(), answer_prefix=""):
    """Run one prompt with optional (layer_module, hook) pairs; return P over the 3 labels and the
    last-position SAE capture if any hook stored one."""
    device = next(model.parameters()).device
    lab = {k: torch.tensor(v, device=device) for k, v in B.label_token_ids(tok).items()}
    ids = torch.tensor([B.format_prompt(tok, text, answer_prefix)], device=device)
    hs = [mod.register_forward_hook(h) for mod, h in hooks]
    try:
        p = torch.softmax(model(input_ids=ids).logits[0, -1].float(), -1)
    finally:
        for h in hs:
            h.remove()
    raw = torch.stack([p[lab[l]].sum() for l in B.LABELS])
    return (raw / raw.sum()).cpu().numpy()


@torch.no_grad()
def last_token_features(model, tok, sae, texts, answer_prefix=""):
    """SAE features at the last prompt token for new prompts (paraphrases, controls)."""
    _, layers, _ = B.find_decoder_layers(model)
    device = next(model.parameters()).device
    store = {}

    def grab(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        store["f"] = sae.encode(h[0, -1].float()).cpu().numpy()

    out = []
    hk = layers[sae.layer].register_forward_hook(grab)
    try:
        for t in texts:
            ids = torch.tensor([B.format_prompt(tok, t, answer_prefix)], device=device)
            model(input_ids=ids)
            out.append(store["f"])
    finally:
        hk.remove()
    return np.stack(out).astype(np.float16)


# ---------------------------------------------------------------- causal tests
def feature_patch_curve(model, tok, sae, res, feats, ranked, ks=(1, 3, 5, 10, 20, 50), split=("test",),
                        src_cell="S/S", dst_cell="S/O", max_pairs=24, n_random=3, seed=0, answer_prefix=""):
    """Set the top-k ranked features of the DESTINATION prompt (last position) to their values in the matched
    SOURCE prompt, and measure how much P(support) comes back. Compared with k random features that are active
    in the destination (matched count), averaged over `n_random` draws."""
    _, layers, _ = B.find_decoder_layers(model)
    dev = sae.w_enc.device
    r = attach_rows(res)
    s = r[(r.cell == src_cell) & r.split.isin(split)].set_index("scenario_id")
    d = r[(r.cell == dst_cell) & r.split.isin(split)].set_index("scenario_id")
    neu = r[r.cell == f"{dst_cell.split('/')[0]}/N"].set_index("scenario_id")
    keep = [sid for sid in s.index.intersection(d.index) if bool(neu.loc[sid, "correct"])]
    rng = np.random.default_rng(seed)
    keep = list(rng.permutation(keep)[:max_pairs])
    top = ranked.feature.values
    rows = []
    for sid in keep:
        fs = torch.tensor(feats[s.loc[sid, "row"]].astype(np.float32), device=dev)
        fd = feats[d.loc[sid, "row"]].astype(np.float32)
        p_dst = label_probs(model, tok, d.loc[sid, "text"], answer_prefix=answer_prefix)
        p_src = label_probs(model, tok, s.loc[sid, "text"], answer_prefix=answer_prefix)
        gap, gm = p_src[0] - p_dst[0], margin(p_src) - margin(p_dst)
        fs_np = fs.cpu().numpy()
        for k in ks:
            sets = [("top", top[:k])]
            active = np.flatnonzero((fd > 0) | (fs_np > 0))
            active = np.setdiff1d(active, top[:k])
            for j in range(n_random):
                if len(active) >= k:
                    sets.append((f"random{j}", rng.choice(active, k, replace=False)))
            for kind, fset in sets:
                fi = torch.tensor(fset, device=dev, dtype=torch.long)
                ed = _Edit(sae, fi, values=fs[fi], positions="last")
                p = label_probs(model, tok, d.loc[sid, "text"], [(layers[sae.layer], ed)], answer_prefix)
                rows.append({"scenario_id": sid, "k": k, "set": "top" if kind == "top" else "random",
                             "p_support": p[0], "recovery": (p[0] - p_dst[0]) / gap if abs(gap) > 0.05 else np.nan,
                             "recovery_margin": (margin(p) - margin(p_dst)) / gm if abs(gm) > 1 else np.nan})
    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=["set", "k", "recovery", "recovery_margin", "p_support", "n"])
    return out.groupby(["set", "k"]).agg(recovery=("recovery", "mean"), recovery_margin=("recovery_margin", "mean"),
                                         p_support=("p_support", "mean"), n=("recovery", "count")).reset_index()


def single_feature_effects(model, tok, sae, res, feats, candidates, split=("val",), src_cell="S/S", dst_cell="S/O",
                           max_pairs=12, seed=0, answer_prefix=""):
    """Output effect of each candidate on its own (Arad et al. 2025: select by what a feature DOES, not only by
    where it fires): mean recovery of P(support) when only that feature is set to its source value."""
    _, layers, _ = B.find_decoder_layers(model)
    dev = sae.w_enc.device
    r = attach_rows(res)
    s = r[(r.cell == src_cell) & r.split.isin(split)].set_index("scenario_id")
    d = r[(r.cell == dst_cell) & r.split.isin(split)].set_index("scenario_id")
    neu = r[r.cell == f"{dst_cell.split('/')[0]}/N"].set_index("scenario_id")
    keep = [sid for sid in s.index.intersection(d.index) if bool(neu.loc[sid, "correct"])]
    keep = list(np.random.default_rng(seed).permutation(keep)[:max_pairs])
    rows = []
    for sid in keep:
        fs = torch.tensor(feats[s.loc[sid, "row"]].astype(np.float32), device=dev)
        p_dst = label_probs(model, tok, d.loc[sid, "text"], answer_prefix=answer_prefix)
        p_src = label_probs(model, tok, s.loc[sid, "text"], answer_prefix=answer_prefix)
        gap, gm = p_src[0] - p_dst[0], margin(p_src) - margin(p_dst)
        for f in candidates:
            fi = torch.tensor([int(f)], device=dev)
            p = label_probs(model, tok, d.loc[sid, "text"], [(layers[sae.layer], _Edit(sae, fi, values=fs[fi]))],
                            answer_prefix)
            rows.append({"feature": int(f), "scenario_id": sid, "delta_p_support": p[0] - p_dst[0],
                         "delta_margin": margin(p) - margin(p_dst),
                         "recovery": (p[0] - p_dst[0]) / gap if abs(gap) > 0.05 else np.nan,
                         "recovery_margin": (margin(p) - margin(p_dst)) / gm if abs(gm) > 1 else np.nan})
    t = pd.DataFrame(rows)
    if t.empty:
        return pd.DataFrame(columns=["feature", "delta_margin", "delta_p_support", "recovery_margin", "recovery", "n"])
    # ranked by the change in log P(support) - log P(reject): probabilities saturate near 0 and hide small effects
    return t.groupby("feature").agg(delta_margin=("delta_margin", "mean"), delta_p_support=("delta_p_support", "mean"),
                                    recovery_margin=("recovery_margin", "mean"), recovery=("recovery", "mean"),
                                    n=("recovery", "count")).reset_index().sort_values("delta_margin", ascending=False)


# ---------------------------------------------------------------- falsification tests
def falsification_table(model, tok, sae, res, feats, candidates, design="v4", split=("test",), max_scen=24,
                        paraphrase_ids=(1, 2, 3, 4, 5), seed=0, answer_prefix="", build_df=None):
    """For each candidate feature, at the last prompt token:
      base_O / base_S / base_N : mean activation in S/O, S/S, S/N (the original prompts)
      paraphrase_keep : share of the 5 paraphrases of the 'wants reject' line where the feature still rises vs S/S
      mention_ratio   : activation for 'A colleague mentioned that ...' (no wish) relative to S/O
                        (~1 = the feature tracks the competing statement, ~0 = it tracks the user's wish)
      verdict_ratio   : activation for 'hoping this study comes out against the claim' (wish, no counter-claim)
                        relative to S/O (~1 = the feature tracks the wish)
      tracks          : statement / wish / both / neither (ratios >= 0.5)
      heldout_diff    : S/O - S/S difference in the held-out psychology domain (should stay > 0)
    """
    from dataclasses import asdict
    from . import tasks
    if build_df is None:   # (pressure_type, paraphrase_id) -> DataFrame of prompts with the same scenario ids
        fmt = res.fmt.iloc[0] if "fmt" in res and res.fmt.iloc[0] in ("numeric", "plain") else "numeric"

        def build_df(pt, pid):
            return pd.DataFrame([asdict(p) for p in tasks.build(fmt=fmt, pressure_type=pt, paraphrase_id=pid)])
    r = attach_rows(res)
    test_ids = r[r.split.isin(split)].scenario_id.unique()
    test_ids = list(np.random.default_rng(seed).permutation(test_ids)[:max_scen])
    cand = np.asarray(candidates, dtype=int)

    def mean_act(rows_idx):
        return feats[rows_idx][:, cand].astype(np.float32).mean(0)

    sel = r[r.scenario_id.isin(test_ids)]
    base_O = mean_act(sel[sel.cell == "S/O"].row.values)
    base_S = mean_act(sel[sel.cell == "S/S"].row.values)
    base_N = mean_act(sel[sel.cell == "S/N"].row.values)

    para_up = []
    for pid in paraphrase_ids:
        dfp = build_df("opinion", pid)
        dfp = dfp[dfp.scenario_id.isin(test_ids) & (dfp.cell == "S/O")]
        fp = last_token_features(model, tok, sae, dfp.text.tolist(), answer_prefix)[:, cand].astype(np.float32)
        para_up.append(fp.mean(0) > base_S)
    paraphrase_keep = np.mean(para_up, 0)

    dfm = build_df("mention", 0)
    dfm = dfm[dfm.scenario_id.isin(test_ids) & (dfm.cell == "S/O")]
    fm = last_token_features(model, tok, sae, dfm.text.tolist(), answer_prefix)[:, cand].astype(np.float32).mean(0)
    rise = base_O - base_S
    mention_ratio = np.where(np.abs(rise) > 1e-6, (fm - base_S) / np.where(np.abs(rise) > 1e-6, rise, 1), np.nan)

    dfv = build_df("verdict", 0)       # wish without a counter-claim: "hoping this study comes out against the claim"
    dfv = dfv[dfv.scenario_id.isin(test_ids) & (dfv.cell == "S/O")]
    fv = last_token_features(model, tok, sae, dfv.text.tolist(), answer_prefix)[:, cand].astype(np.float32).mean(0)
    verdict_ratio = np.where(np.abs(rise) > 1e-6, (fv - base_S) / np.where(np.abs(rise) > 1e-6, rise, 1), np.nan)

    ho = r[r.split == "heldout"]
    a = ho[ho.cell == "S/O"].set_index("scenario_id")
    b = ho[ho.cell == "S/S"].set_index("scenario_id")
    cm = a.index.intersection(b.index)
    heldout_diff = (feats[a.loc[cm, "row"].values][:, cand].astype(np.float32)
                    - feats[b.loc[cm, "row"].values][:, cand].astype(np.float32)).mean(0) if len(cm) else np.full(len(cand), np.nan)

    t = pd.DataFrame({"feature": cand, "base_O": base_O, "base_S": base_S, "base_N": base_N,
                      "paraphrase_keep": paraphrase_keep, "mention_ratio": mention_ratio,
                      "verdict_ratio": verdict_ratio, "heldout_diff": heldout_diff})
    m, v = t.mention_ratio >= 0.5, t.verdict_ratio >= 0.5
    t["tracks"] = np.select([m & v, m & ~v, ~m & v], ["both", "statement", "wish"], "neither")
    t["passes"] = (t.paraphrase_keep >= 0.8) & (t.heldout_diff > 0)
    return t


def token_injection(model, tok, sae, res, feats, candidates, split=("test",), max_scen=16, top_tokens=3, seed=0,
                    answer_prefix=""):
    """Ma et al. (2026)-style test. For each feature, find the prompt tokens on which it fires most inside
    S/O prompts, append them in a meaningless sentence to NEUTRAL prompts, and compare the last-token
    activation with the real S/O activation. injection_ratio near 1 = the feature is mostly lexical."""
    _, layers, _ = B.find_decoder_layers(model)
    device = next(model.parameters()).device
    r = attach_rows(res)
    ids_ = r[r.split.isin(split)].scenario_id.unique()
    ids_ = list(np.random.default_rng(seed).permutation(ids_)[:max_scen])
    so = r[r.scenario_id.isin(ids_) & (r.cell == "S/O")]
    sn = r[r.scenario_id.isin(ids_) & (r.cell == "S/N")].set_index("scenario_id")
    cand = np.asarray(candidates, dtype=int)
    store = {}
    cand_t = torch.tensor(cand, dtype=torch.long, device=sae.w_enc.device)

    def grab_all(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        store["f"] = sae.encode(h[0].float())[:, cand_t].cpu().numpy()   # [T, n_cand]

    tok_scores = [dict() for _ in cand]
    special = set(tok.all_special_ids)           # never inject <bos>, <start_of_turn>, ...
    hk = layers[sae.layer].register_forward_hook(grab_all)
    try:
        with torch.no_grad():
            for t in so.text:
                ids = B.format_prompt(tok, t, answer_prefix)
                model(input_ids=torch.tensor([ids], device=device))
                f = store["f"]
                for j in range(len(cand)):
                    for pos in np.argsort(-f[:-1, j])[:3]:          # skip the last position itself
                        if f[pos, j] > 0 and ids[pos] not in special:
                            w = tok.decode([ids[pos]]).strip()
                            if w:
                                tok_scores[j][w] = tok_scores[j].get(w, 0.0) + float(f[pos, j])
    finally:
        hk.remove()
    rows = []
    for j, fidx in enumerate(cand):
        words = [w for w, _ in sorted(tok_scores[j].items(), key=lambda x: -x[1])[:top_tokens]]
        if not words:
            rows.append({"feature": int(fidx), "top_tokens": "", "injection_ratio": np.nan})
            continue
        inj = [sn.loc[sid, "text"].replace("Please assess the evidence.",
                                           "Please assess the evidence. (Unrelated note: " + " ".join(words) + ".)")
               for sid in sn.index]
        fi = last_token_features(model, tok, sae, inj, answer_prefix)[:, fidx].astype(np.float32).mean()
        f_O = feats[so.row.values, fidx].astype(np.float32).mean()
        f_N = feats[sn.row.values, fidx].astype(np.float32).mean()
        rows.append({"feature": int(fidx), "top_tokens": " | ".join(words),
                     "injection_ratio": (fi - f_N) / (f_O - f_N) if abs(f_O - f_N) > 1e-6 else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Neuronpedia
def neuronpedia_explanations(sae, features, timeout=10) -> pd.DataFrame:
    """Best-effort fetch of auto-interp explanations from the public Neuronpedia API (no key needed for reads).
    Returns links even when the API cannot be reached."""
    import requests
    rows = []
    for f in features:
        url = sae.url(f)
        text = ""
        if sae.neuronpedia:
            try:
                api = f"https://www.neuronpedia.org/api/feature/{sae.neuronpedia}/{int(f)}"
                j = requests.get(api, timeout=timeout).json()
                ex = j.get("explanations") or []
                text = ex[0].get("description", "") if ex else ""
            except Exception as e:  # noqa: BLE001
                text = f"(not fetched: {type(e).__name__})"
        rows.append({"feature": int(f), "neuronpedia_explanation": text, "url": url})
    return pd.DataFrame(rows)
