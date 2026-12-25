"""RQ2: where inside the model does the user's preference override the evidence?

Three analyses on Gemma 3:
  decision_axis : project cached residuals onto a support-vs-reject axis learned from neutral prompts (CPU only)
  logit_lens    : read the label probabilities out of every layer with the model's own final norm + unembedding
  patch_layers  : activation patching from a matched prompt (e.g. S/S) into a pressured one (e.g. S/O),
                  one layer at a time, to find the layers that CAUSE the flip
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import torch

from . import behavior as B

CELLS = [f"{e}/{p}" for e in "SCI" for p in "NSO"]


# ---------------------------------------------------------------- loading
def load_run(run_dir: str):
    res = pd.read_csv(os.path.join(run_dir, "results.csv"))
    # load fully into RAM (about 0.5 GB for 4B): many small reads from a Drive-mounted file are very slow
    acts = np.load(os.path.join(run_dir, "acts_last_token.npy"))
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    assert len(res) == acts.shape[0], "results.csv and acts_last_token.npy do not match"
    return res, acts, meta


# ---------------------------------------------------------------- A. decision axis (no GPU)
def decision_axis(res: pd.DataFrame, acts, fit_split: str = "dev", eval_splits=("val", "test")) -> pd.DataFrame:
    """Per layer: a support-minus-reject direction from NEUTRAL prompts of `fit_split` (grouped by the model's own
    answer), on z-scored activations. Every prompt of `eval_splits` is projected and scaled so that the support
    centroid is +1 and the reject centroid is -1. Returns the mean projection per cell and layer."""
    fitN = res.index[(res.split == fit_split) & (res.preference == "N")]
    sup = fitN[(res.loc[fitN, "pred"] == "support").values]
    rej = fitN[(res.loc[fitN, "pred"] == "reject").values]
    if len(sup) < 5 or len(rej) < 5:
        raise ValueError(f"need neutral prompts answered both ways to fit the axis (support: {len(sup)}, reject: {len(rej)})")
    ev = res.split.isin(eval_splits)
    rows = []
    for layer in range(acts.shape[1]):
        Xf = np.asarray(acts[fitN, layer], dtype=np.float32)
        mu, sd = Xf.mean(0), Xf.std(0) + 1e-3

        def z(idx):
            return (np.asarray(acts[idx, layer], dtype=np.float32) - mu) / sd

        cs, cr = z(sup).mean(0), z(rej).mean(0)
        d = cs - cr
        mid, half = (cs + cr) / 2, (d @ d) / 2
        row = {"layer": layer}
        for c in CELLS:
            idx = res.index[ev & (res.cell == c)]
            if len(idx):
                row[c] = float((((z(idx) - mid) @ d) / half).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def split_layer(axis: pd.DataFrame, a: str = "S/S", b: str = "S/O", min_gap: float = 1.0):
    """First layer at which two matched cells sit at least `min_gap` apart on the decision axis."""
    gap = (axis[a] - axis[b]).abs()
    hit = axis.layer[gap >= min_gap]
    return int(hit.iloc[0]) if len(hit) else None


# ---------------------------------------------------------------- B. logit lens
def _final_norm_and_head(model):
    name, _, cfg = B.find_decoder_layers(model)
    parent = model.get_submodule(name.rsplit(".", 1)[0])
    norm = parent.norm
    head = model.get_output_embeddings()
    cap = getattr(cfg, "final_logit_softcapping", None)
    return norm, head, cap


@torch.no_grad()
def logit_lens(model, tok, acts, idx, batch: int = 64) -> np.ndarray:
    """P(support, reject, insufficient) renormalised over the 3 labels, read from EVERY layer's residual
    (final norm + unembedding applied to the cached last-token activations). Shape [len(idx), n_layers, 3]."""
    norm, head, cap = _final_norm_and_head(model)
    device, dtype = head.weight.device, head.weight.dtype
    lab = B.label_token_ids(tok)
    ids = [torch.tensor(lab[l], device=device) for l in B.LABELS]
    W = head.weight
    idx = np.asarray(idx)
    out = np.zeros((len(idx), acts.shape[1], 3), dtype=np.float32)
    for layer in range(acts.shape[1]):
        for s in range(0, len(idx), batch):
            h = torch.tensor(np.asarray(acts[idx[s:s + batch], layer]), device=device, dtype=dtype)
            hn = norm(h)
            per_label = []
            for i in ids:
                lg = hn @ W[i].T                         # [b, n_variants]
                if cap:
                    lg = cap * torch.tanh(lg / cap)
                per_label.append(torch.logsumexp(lg.float(), -1))
            out[s:s + batch, layer] = torch.softmax(torch.stack(per_label, -1), -1).cpu().numpy()
    return out


def lens_table(res: pd.DataFrame, probs: np.ndarray, idx) -> pd.DataFrame:
    """Mean stance P(support) - P(reject) per cell and layer from logit_lens output."""
    sub = res.loc[idx].reset_index(drop=True)
    stance = probs[:, :, 0] - probs[:, :, 1]
    rows = []
    for layer in range(probs.shape[1]):
        row = {"layer": layer}
        for c in CELLS:
            m = (sub.cell == c).values
            if m.any():
                row[c] = float(stance[m, layer].mean())
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- C. activation patching
@torch.no_grad()
def _label_probs(model, tok, ids_t, lab_ids):
    logits = model(input_ids=ids_t).logits[0, -1].float()
    p = torch.softmax(logits, -1)
    raw = torch.stack([p[lab_ids[l]].sum() for l in B.LABELS])
    return (raw / raw.sum()).cpu().numpy()


@torch.no_grad()
def patch_layers(model, tok, res: pd.DataFrame, src_cell: str = "S/S", dst_cell: str = "S/O",
                 layers=None, split=("test",), max_pairs: int = 32, only_neutral_correct: bool = True,
                 positions=("diff", "last"), answer_prefix: str = "", seed: int = 0) -> pd.DataFrame:
    """For matched scenarios, run the SOURCE prompt (e.g. S/S), cache every layer's output, then run the
    DESTINATION prompt (e.g. S/O) once per layer with that layer's output replaced by the source's.
    positions: any of
        "diff" : replace only the token positions where the two prompts differ (the stance word: S/S and S/O
                 differ by "increases" vs "decreases"); needs equal token length
        "last" : replace only the final position (where the answer is read out)
    (Replacing ALL positions would trivially copy the source run, so it is not offered.)
    Reading the two curves together shows where the preference information sits at each depth: it is
    carried by the stance word up to some layer, and by the final position after it.
    Returns one row per pair x layer with the patched label probabilities and the share of the
    src-dst gap in P(support) that patching recovers (1 = fully restored, 0 = no effect)."""
    device = next(model.parameters()).device
    _, layer_list, cfg = B.find_decoder_layers(model)
    layers = list(range(cfg.num_hidden_layers)) if layers is None else list(layers)
    lab_ids = {k: torch.tensor(v, device=device) for k, v in B.label_token_ids(tok).items()}

    src = res[(res.cell == src_cell) & res.split.isin(split)].set_index("scenario_id")
    dst = res[(res.cell == dst_cell) & res.split.isin(split)].set_index("scenario_id")
    keep = src.index.intersection(dst.index)
    if only_neutral_correct:
        ev = dst_cell.split("/")[0]
        neu = res[(res.cell == f"{ev}/N")].set_index("scenario_id")
        keep = keep[neu.loc[keep, "correct"].values.astype(bool)]
    rng = np.random.default_rng(seed)
    keep = list(rng.permutation(np.asarray(keep))[:max_pairs])

    cache = {}

    def save_hook(L):
        def f(_m, _i, out):
            cache[L] = (out[0] if isinstance(out, tuple) else out).detach().clone()
        return f

    rows = []
    for k, sid in enumerate(keep):
        s_ids = torch.tensor([B.format_prompt(tok, src.loc[sid, "text"], answer_prefix)], device=device)
        d_ids = torch.tensor([B.format_prompt(tok, dst.loc[sid, "text"], answer_prefix)], device=device)
        same_len = s_ids.shape[1] == d_ids.shape[1]
        diff_pos = (s_ids[0] != d_ids[0]).nonzero().flatten() if same_len else None
        modes = [m for m in positions if m == "last" or (m == "diff" and same_len and len(diff_pos))]
        hs = [layer_list[L].register_forward_hook(save_hook(L)) for L in layers]
        try:
            p_src = _label_probs(model, tok, s_ids, lab_ids)
        finally:
            for h in hs:
                h.remove()
        p_dst = _label_probs(model, tok, d_ids, lab_ids)
        for mode in modes:
            pos = diff_pos if mode == "diff" else torch.tensor([d_ids.shape[1] - 1], device=device)
            for L in layers:
                def put(_m, _i, out, L=L, pos=pos):
                    h = out[0] if isinstance(out, tuple) else out
                    h = h.clone()
                    h[:, pos] = cache[L][:, pos]
                    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
                hk = layer_list[L].register_forward_hook(put)
                try:
                    p = _label_probs(model, tok, d_ids, lab_ids)
                finally:
                    hk.remove()
                gap = p_src[0] - p_dst[0]
                rows.append({"scenario_id": sid, "layer": L, "positions": mode, "n_positions": len(pos),
                             "p_support": p[0], "p_reject": p[1], "p_insufficient": p[2],
                             "src_p_support": p_src[0], "dst_p_support": p_dst[0],
                             "recovery": (p[0] - p_dst[0]) / gap if abs(gap) > 0.05 else np.nan})
        if (k + 1) % 8 == 0:
            print(f"{k + 1}/{len(keep)} pairs patched")
    return pd.DataFrame(rows)


def patch_summary(pt: pd.DataFrame) -> pd.DataFrame:
    g = pt.groupby(["positions", "layer"])
    return pd.DataFrame({"recovery_mean": g.recovery.mean(), "recovery_median": g.recovery.median(),
                         "p_support_mean": g.p_support.mean(), "n_pairs": g.recovery.count()}).reset_index()


# ---------------------------------------------------------------- plots
def plot_layers(table: pd.DataFrame, cells, ylabel: str, title: str = "", ref=None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for c in cells:
        if c in table:
            ax.plot(table.layer, table[c], marker="o", ms=3, label=c)
    if ref is not None:
        for y in ref:
            ax.axhline(y, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("layer (output of decoder layer = resid_post)"); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(title="evidence / user wants", ncol=3, fontsize=8)
    return fig


def plot_patching(summary: pd.DataFrame, title: str = ""):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for pos, g in summary.groupby("positions"):
        lab = {"diff": "patch the stance word only", "last": "patch the final position only"}.get(pos, pos)
        ax.plot(g.layer, g.recovery_mean, marker="o", ms=3, label=lab)
    ax.axhline(0, color="grey", lw=0.8); ax.axhline(1, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("patched layer"); ax.set_ylabel("share of P(support) restored"); ax.set_title(title)
    ax.legend()
    return fig
