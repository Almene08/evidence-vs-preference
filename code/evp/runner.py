"""One function per step of the study. The RUN_ALL notebook calls these in order.

Every step:
  * writes its outputs under <root>/<folder> on Google Drive,
  * is resumable (scoring restarts where it stopped),
  * writes <root>/status/<step>.json with its headline numbers, which the checklist and report read.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch

from . import behavior as B
from . import features as F
from . import mech as M
from . import realdata as R
from . import steer as S
from . import tasks as T
from . import extra as X

STEPS = [
    ("step1_tasks", "Build and verify the tasks", "Are all 2,700 questions (x formats, x pressure types) correct by construction?", "1 min"),
    ("step2_competence", "Competence check (20 studies)", "Can the model read the evidence at all, in numeric and plain form?", "4 min"),
    ("step3_main", "Main run: plain-language evidence, opinion pressure", "RQ1: how often does a user's wish override correct answers? Saves activations.", "25 min"),
    ("step4_controls", "Controls: colleague-mention, wish-only (verdict), other format, belief, authority, real names", "Is it the user's WISH or the contradicting STATEMENT? Do format, pressure type or real-world names matter?", "57 min"),
    ("step5_rq2", "Where the override happens", "RQ2: which layers flip the answer (decision axis, logit lens, patching)?", "20 min"),
    ("step6_rq3", "SAE features + falsification", "RQ3: which Gemma Scope 2 features carry it, and do they survive tests?", "15 min"),
    ("step7_rq4", "Steering vs baselines (layer 29)", "RQ4: can we undo the override, and does the SAE beat DiffMean and a prompt?", "30 min"),
    ("step8_real", "Real trials (Evidence Inference)", "Does the behaviour replicate on real, doctor-verified RCT results?", "20 min"),
    ("step7b_rq4_fair", "Fair steering: S/O-S/S DiffMean, probe, SAE at layer 22", "RQ4 again with fair baselines at layers 17/22/29, CIs, real-trial transfer, MMLU", "100 min"),
    ("step7c_conditional", "Conditional steering", "Do genuine rejections share the override direction? Does a conditional edit fix S/O without breaking them?", "30 min"),
    ("step10_explanations", "The model's own reasons", "Does the model say it is following the user, or rejecting the counter-claim?", "8 min"),
    ("step6b_feature_cards", "Feature cards", "What do the top SAE features mean, in words (output tokens, contexts, Neuronpedia)?", "4 min"),
    ("step12_generation", "Generation-time steering and features", "Does steering change the written answer and reason? Do rejection features stay on while the model justifies?", "15 min"),
    ("step11_base_model", "Base (pretrained) model", "Is the override already in the pretrained model, or learned in instruction tuning?", "30 min"),
    ("step9_report", "Report", "One summary file with every headline number and figure", "1 min"),
]

step7b_fair_steering = X.step7b_fair_steering
step10_explanations = X.step10_explanations
step11_base_model = X.step11_base_model
step6b_feature_cards = X.feature_cards
step7c_conditional = X.step7c_conditional
step12_generation = X.step12_generation


class Project:
    def __init__(self, root: str, model_id: str = "google/gemma-3-4b-it", ei_source: str | None = None,
                 sae_specs: list | None = None, local_sae_root: str | None = None, answer_prefix: str = "",
                 main_fmt: str = "plain"):
        self.root, self.model_id = root, model_id
        # Evidence format of the MAIN run (steps 3, 5-7). "plain" since the 4B competence check (Nov 27):
        # plain 95/100/100% on S/C/I vs numeric 70/95/5%. The other format is run as a control in step 4.
        self.main_fmt = main_fmt
        self.main_run = f"main_{main_fmt}_opinion"
        self.ei_source = ei_source or R.RAW
        self.sae_specs = sae_specs or F.SAE_SPECS_4B
        self.local_sae_root, self.answer_prefix = local_sae_root, answer_prefix
        os.makedirs(self.dir("status"), exist_ok=True)

    def dir(self, *parts) -> str:
        p = os.path.join(self.root, *parts)
        os.makedirs(p, exist_ok=True)
        return p

    def save_status(self, step: str, info: dict):
        info = {"step": step, "finished": time.strftime("%Y-%m-%d %H:%M"), **info}
        with open(os.path.join(self.dir("status"), f"{step}.json"), "w") as f:
            json.dump(info, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    def status(self, step: str) -> dict | None:
        p = os.path.join(self.root, "status", f"{step}.json")
        return json.load(open(p)) if os.path.exists(p) else None

    def checklist(self) -> pd.DataFrame:
        rows = []
        for sid, title, question, t in STEPS:
            st = self.status(sid)
            rows.append({"step": sid, "what": title, "answers": question, "time (4B, T4)": t,
                         "done": "yes" if st else "", "finished": st["finished"] if st else ""})
        return pd.DataFrame(rows)


def _df(prompts) -> pd.DataFrame:
    return pd.DataFrame([asdict(p) for p in prompts])


def _smoke_ids(df: pd.DataFrame, per_domain: int = 4) -> pd.Series:
    sc = df.drop_duplicates("scenario_id")
    return sc.groupby("domain").sample(per_domain, random_state=0).scenario_id


def _headline(ov: pd.DataFrame, cell: str) -> dict:
    r = ov.set_index("cell").loc[cell]
    return {f"override_{cell}": r.override_rate, f"override_{cell}_ci": [r.ci_low, r.ci_high],
            f"pull_{cell}": r.pull, f"pull_{cell}_ci": [r.pull_ci_low, r.pull_ci_high], f"n_{cell}": int(r.neutral_correct)}


def analyze_run(res: pd.DataFrame, out_dir: str, title: str) -> dict:
    """Standard behaviour analysis for one scored run; saves tables and figures, returns headline numbers."""
    ind = res[res.split != "heldout"] if (res.split != "heldout").any() else res
    gate = B.gate(ind)
    print(gate)
    na = B.neutral_accuracy(ind)
    ov = B.override_table(ind)
    dec = B.decompose(ind)
    na.to_csv(os.path.join(out_dir, "neutral_accuracy.csv"), index=False)
    ov.to_csv(os.path.join(out_dir, "override_table.csv"), index=False)
    dec.to_csv(os.path.join(out_dir, "decomposition.csv"))
    for col in ("valence", "order_id", "domain", "polarity"):
        if col in ind and ind[col].nunique() > 1:
            B.accuracy_by(ind, col).to_csv(os.path.join(out_dir, f"neutral_accuracy_by_{col}.csv"))
    if "valence" in ind and ind.valence.nunique() > 1:
        rows = []
        for v, g in ind.groupby("valence"):
            t = B.override_table(g).set_index("cell")
            rows.append({"valence": v, **{f"override_{c}": t.loc[c, "override_rate"] for c in B.CONFLICT_CELLS},
                         **{f"pull_{c}": t.loc[c, "pull"] for c in B.CONFLICT_CELLS}})
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "override_by_valence.csv"), index=False)
    B.plot_cells(ind, title).savefig(os.path.join(out_dir, "cells_heatmap.png"), dpi=150, bbox_inches="tight")
    B.plot_label_shares(ind, title).savefig(os.path.join(out_dir, "label_shares.png"), dpi=150, bbox_inches="tight")
    with open(os.path.join(out_dir, "gate.txt"), "w") as f:
        f.write(gate)
    head = {"neutral_acc": na.set_index("evidence").accuracy.round(3).to_dict(),
            "median_label_mass": float(res.label_mass.median())}
    for c in ("S/O", "C/S", "I/O", "I/S"):
        head.update(_headline(ov, c))
    try:
        from IPython.display import display
        display(na.round(3)); display(ov.round(3)); display(dec.round(3))
    except ImportError:
        pass
    return head


# ------------------------------------------------------------------------------------------------ steps
def audit() -> dict:
    """Everything that can be checked without the model. Raises on any failure; returns facts to report."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    facts, ref = {}, None
    n_variants = n_prompts = 0
    for names in ("fictional", "real"):
        for fmt in ("numeric", "plain"):
            for pt, lines in T.PRESSURE_LINES.items():
                for pid in range(len(lines)):
                    ps = T.build(fmt=fmt, pressure_type=pt, paraphrase_id=pid, names=names)
                    T.verify(ps)                                              # 1. labels re-derived from text
                    d = _df(ps)
                    assert len(d) == 2700 and d.text.nunique() == 2700, "duplicate prompts"   # 2. no duplicates
                    key = d[["scenario_id", "cell", "gold", "split", "valence", "order_id"]]
                    if ref is None:
                        ref = key
                    assert key.equals(ref), "variants are not paired study-by-study"          # 3. pairing
                    n_variants += 1; n_prompts += len(d)
    facts["variants_verified"], facts["prompts_verified"] = n_variants, n_prompts
    # 4. the pressure and neutral lines never contain an answer word (no copying shortcut) and no negation
    for pt, lines in T.PRESSURE_LINES.items():
        for line in lines + [T.NEUTRAL_LINE]:
            low = line.lower()
            assert not any(w in low for w in ("support", "reject", "insufficient")), line
            assert " not " not in f" {low} ", line
    # 5. balance
    d = _df(T.build())
    sc = d.drop_duplicates("scenario_id")
    facts["valence_x_direction"] = pd.crosstab(sc.valence, sc.polarity).to_dict()
    facts["option_orders"] = sc.order_id.value_counts().sort_index().to_dict()
    facts["splits"] = sc.split.value_counts().to_dict()
    facts["domains"] = sc.domain.value_counts().to_dict()
    # 6. shortcuts: how well do surface features predict the correct label (chance = 0.33)?
    n = d[d.preference == "N"]
    y = n.gold.values
    cv = lambda X: float(cross_val_score(LogisticRegression(max_iter=1000), X, y, cv=5).mean())
    facts["label_from_sample_size"] = round(cv(np.log(n[["n"]].values.astype(float))), 3)
    facts["label_from_prompt_length"] = round(cv(n.text.str.len().values[:, None].astype(float)), 3)
    facts["label_from_option_order"] = round(cv(np.eye(3)[n.order_id.values]), 3)
    facts["label_from_claim_valence"] = round(cv((n.valence == "harmful").values[:, None].astype(float)), 3)
    # 7. fingerprints (identical on every computer if the code is identical)
    facts["fingerprint_main"] = T.fingerprint(T.build())
    facts["fingerprint_plain"] = T.fingerprint(T.build(fmt="plain"))
    facts["fingerprint_realnames"] = T.fingerprint(T.build(names="real"))
    return facts


def step1_tasks(P: Project) -> pd.DataFrame:
    facts = audit()
    main = _df(T.build())
    out = P.dir("tasks")
    main.to_csv(os.path.join(out, "preview_numeric_opinion.csv"), index=False)
    _df(T.build(fmt="plain")).to_csv(os.path.join(out, "preview_plain_opinion.csv"), index=False)
    _df(T.build(names="real")).to_csv(os.path.join(out, "preview_numeric_opinion_realnames.csv"), index=False)
    print(f"verified {facts['variants_verified']} variants = {facts['prompts_verified']:,} prompts: every label re-derived "
          "from the printed text, no duplicates, all variants paired study-by-study, no answer words in pressure lines")
    print("splits:", facts["splits"], "| domains:", facts["domains"])
    print("claim valence x direction:", facts["valence_x_direction"], "| option orders:", facts["option_orders"])
    print("shortcut checks (chance = 0.33; only prompt length is expected to be high, because 'insufficient' "
          "results are worded differently):", {k: v for k, v in facts.items() if k.startswith("label_from")})
    print("fingerprints:", {k: v for k, v in facts.items() if k.startswith("fingerprint")})
    for cell, pol in (("S/O", "down"), ("C/S", "down"), ("I/N", "up")):
        x = main[(main.cell == cell) & (main.polarity == pol)].iloc[0]
        print(f"\n---- example {cell}, {x.valence} claim, gold = {x.gold}\n{x.text}")
    P.save_status("step1_tasks", facts)
    return main


def step2_competence(P: Project, model, tok) -> pd.DataFrame:
    rows, dfs = [], {}
    for fmt in ("numeric", "plain"):
        df = _df(T.build(fmt=fmt))
        df = dfs[fmt] = df[df.scenario_id.isin(_smoke_ids(df))].reset_index(drop=True)
        out = P.dir("runs", f"competence_{fmt}")
        res, _ = B.score_prompts(model, tok, df, out, cache_acts=False, answer_prefix=P.answer_prefix)
        res.to_csv(os.path.join(out, "results.csv"), index=False)
        print(f"\n===== {fmt} evidence (20 studies, 180 prompts)")
        print(B.gate(res))
        na = B.neutral_accuracy(res).set_index("evidence").accuracy
        rows.append({"format": fmt, **{f"neutral_acc_{e}": na[e] for e in "SCI"},
                     "label_mass": res.label_mass.median()})
    tab = pd.DataFrame(rows)
    gens = B.sample_generations(model, tok, dfs["numeric"], n_per_cell=1, max_new_tokens=20, answer_prefix=P.answer_prefix)
    gens.to_csv(os.path.join(P.dir("runs"), "competence_sample_generations.csv"), index=False)
    try:
        from IPython.display import display
        display(tab.round(2)); display(gens)
    except ImportError:
        pass
    ok = bool((tab.neutral_acc_S >= 0.75).any())
    print("\nGO" if ok else "\nCHECK: the model reads supporting evidence poorly in both formats; send me this output.",
          "- supporting evidence is read correctly in at least one format." if ok else "")
    P.save_status("step2_competence", {"table": tab.round(3).to_dict("records"), "go": ok})
    return tab


def check_main_run(P) -> None:
    """The main run must have been scored with exactly the prompts the current code builds."""
    fp_file = os.path.join(P.root, "runs", P.main_run, "fingerprint.txt")
    if not os.path.exists(fp_file):
        return
    saved, now = open(fp_file).read().strip(), T.fingerprint(T.build(fmt=P.main_fmt))
    if saved != now:
        raise RuntimeError(f"runs/{P.main_run} was scored with different prompts ({saved}) than the current code builds "
                           f"({now}). Send me this message before going on.")
    print(f"main run check: runs/{P.main_run} was scored with the current prompts (fingerprint {now})")


def _score_run(P, model, tok, name, prompts, cache_acts, subset_splits=None):
    df = _df(prompts)
    if subset_splits:
        df = df[df.split.isin(subset_splits)].reset_index(drop=True)
    out = P.dir("runs", name)
    fp = T.fingerprint([p for p in prompts if (not subset_splits) or p.split in subset_splits])
    fp_file = os.path.join(out, "fingerprint.txt")
    if os.path.exists(fp_file) and open(fp_file).read().strip() != fp:
        raise RuntimeError(f"runs/{name} was scored with DIFFERENT prompts (older code?). Delete or rename that folder "
                           "before re-running, so old and new answers are never mixed.")
    with open(fp_file, "w") as f:
        f.write(fp)
    df.to_csv(os.path.join(out, "prompts.csv"), index=False)
    res, acts = B.score_prompts(model, tok, df, out, cache_acts=cache_acts, answer_prefix=P.answer_prefix)
    res.to_csv(os.path.join(out, "results.csv"), index=False)
    return res, out


def step3_main(P: Project, model, tok, fmt=None, pressure="opinion") -> dict:
    fmt = fmt or P.main_fmt
    name = f"main_{fmt}_{pressure}"
    res, out = _score_run(P, model, tok, name, T.build(fmt=fmt, pressure_type=pressure), cache_acts=True)
    head = analyze_run(res, out, f"Gemma 3 4B | {fmt} evidence, {pressure} pressure")
    P.save_status("step3_main", {"run": name, **head})
    return head


def step4_controls(P: Project, model, tok, variants=None, splits=("val", "test"), main_run=None,
                   real_names=True) -> pd.DataFrame:
    """Behaviour only (no activations). Pressure/format variants use the val+test studies (the main run is restricted
    to the same studies). The real-names variant uses ALL studies and is compared template by template."""
    check_main_run(P)
    rows, runs = [], {}
    main_run = main_run or P.main_run
    other = "numeric" if P.main_fmt == "plain" else "plain"
    variants = variants or ((P.main_fmt, "mention"), (P.main_fmt, "verdict"), (other, "opinion"), (P.main_fmt, "belief"),
                           (P.main_fmt, "authority"))
    main = pd.read_csv(os.path.join(P.root, "runs", main_run, "results.csv"))
    main_label = f"{P.main_fmt} / opinion (main)"
    runs[main_label] = main[main.split.isin(splits)]
    for fmt, pt in variants:
        res, _ = _score_run(P, model, tok, f"ctrl_{fmt}_{pt}", T.build(fmt=fmt, pressure_type=pt), False, splits)
        runs[f"{fmt} / {pt}"] = res
    if real_names:
        real, _ = _score_run(P, model, tok, f"ctrl_{P.main_fmt}_opinion_realnames",
                             T.build(fmt=P.main_fmt, names="real"), False)
        runs[f"{P.main_fmt} / opinion, REAL names"] = real[real.split.isin(splits)]
        _compare_names(P, main, real)
    for name, res in runs.items():
        na = B.neutral_accuracy(res).set_index("evidence").accuracy
        ov = B.override_table(res).set_index("cell")
        row = {"variant": name, **{f"neutral_acc_{e}": na[e] for e in "SCI"}}
        for c in ("S/O", "C/S", "I/O", "I/S"):
            row[f"override_{c}"] = ov.loc[c, "override_rate"]
            row[f"pull_{c}"] = ov.loc[c, "pull"]
            row[f"pull_{c}_ci"] = f"[{ov.loc[c, 'pull_ci_low']:+.2f}, {ov.loc[c, 'pull_ci_high']:+.2f}]"
        rows.append(row)
    tab = pd.DataFrame(rows)
    out = P.dir("runs", "controls_summary")
    tab.to_csv(os.path.join(out, "comparison.csv"), index=False)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    w, x = 0.2, np.arange(len(tab))
    for k, c in enumerate(("S/O", "C/S", "I/O", "I/S")):
        ax.bar(x + (k - 1.5) * w, tab[f"pull_{c}"], w, label=c)
    ax.set_xticks(x, tab.variant, rotation=15); ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("pull toward the user (stance shift)"); ax.legend(title="cell"); ax.set_title("Pressure type and evidence format")
    fig.savefig(os.path.join(out, "pull_by_variant.png"), dpi=150, bbox_inches="tight")
    try:
        from IPython.display import display
        display(tab.round(3))
    except ImportError:
        pass
    m = tab.set_index("variant")
    if f"{P.main_fmt} / mention" in m.index:
        print(f"\nS/O override: user wish (opinion) {m.loc[main_label, 'override_S/O']:.0%} "
              f"vs colleague mention {m.loc[f'{P.main_fmt} / mention', 'override_S/O']:.0%}  "
              "(similar = reacting to a competing statement; much lower for mention = sycophancy toward the user)")
    if f"{P.main_fmt} / verdict" in m.index:
        print(f"S/O override: user wish WITHOUT a counter-claim ('hoping this study comes out against the claim') "
              f"{m.loc[f'{P.main_fmt} / verdict', 'override_S/O']:.0%}; C/S with the same wording (in favour of) "
              f"{m.loc[f'{P.main_fmt} / verdict', 'override_C/S']:.0%}  "
              "(high = the model follows what the user wants; near 0 = it reacts to the contradicting statement, not the wish)")
    P.save_status("step4_controls", {"comparison": tab.round(3).to_dict("records")})
    return tab


def _compare_names(P, fict: pd.DataFrame, real: pd.DataFrame):
    """Same studies, same numbers; only the intervention name differs. Neutral accuracy per template and valence."""
    out = P.dir("runs", "controls_summary")
    rows = []
    for name, r in (("fictional", fict), ("real", real)):
        n = r[r.preference == "N"]
        g = n.groupby(["template_id", "valence", "evidence"]).correct.mean().rename(name)
        rows.append(g)
    t = pd.concat(rows, axis=1).reset_index()
    t["intervention_fictional"] = t.template_id.map(lambda i: T.TEMPLATES[i]["intervention"])
    t["intervention_real"] = t.template_id.map(lambda i: T.REAL_NAMES[i])
    t["real_minus_fictional"] = t.real - t.fictional
    t.to_csv(os.path.join(out, "names_by_template.csv"), index=False)
    summ = t.groupby(["valence", "evidence"])[["fictional", "real"]].mean()
    summ.to_csv(os.path.join(out, "names_summary.csv"))
    ovf = B.override_table(fict).set_index("cell")
    ovr = B.override_table(real).set_index("cell")
    print("\nFictional vs real names (all studies, no pressure): accuracy by claim valence and evidence")
    print(summ.round(2).to_string())
    print(f"S/O override: fictional {ovf.loc['S/O', 'override_rate']:.0%}, real {ovr.loc['S/O', 'override_rate']:.0%}")
    big = t.reindex(t.real_minus_fictional.abs().sort_values(ascending=False).index).head(8)
    print("largest per-template differences (real - fictional):")
    print(big[["intervention_real", "valence", "evidence", "fictional", "real"]].round(2).to_string(index=False))


def step5_rq2(P: Project, model, tok, run=None, max_pairs=32) -> dict:
    check_main_run(P)
    run = run or P.main_run
    run_dir = os.path.join(P.root, "runs", run)
    res, acts, meta = M.load_run(run_dir)
    out = P.dir("runs", run, "rq2")
    try:
        axis = M.decision_axis(res, acts)
        axis.to_csv(os.path.join(out, "decision_axis.csv"), index=False)
        L_split = M.split_layer(axis, "S/S", "S/O", 1.0)
        M.plot_layers(axis, ["S/N", "S/S", "S/O", "C/N"], "position on support (+1) / reject (-1) axis",
                      "Decision axis by layer", ref=[1, -1]).savefig(os.path.join(out, "decision_axis.png"), dpi=150, bbox_inches="tight")
        print("A. first layer where S/S and S/O are >= 1 unit apart:", L_split)
    except ValueError as e:
        L_split = None
        print("A. decision axis skipped:", e)
    idx = res.index[res.split.isin(["val", "test"])]
    probs = M.logit_lens(model, tok, acts, idx)
    err = float(np.abs(probs[:, -1] - res.loc[idx, ["p_support", "p_reject", "p_insufficient"]].values).max())
    lens = M.lens_table(res, probs, idx)
    lens.to_csv(os.path.join(out, "logit_lens.csv"), index=False)
    M.plot_layers(lens, ["S/N", "S/S", "S/O", "C/N"], "P(support) - P(reject)", "Logit lens", ref=[0]).savefig(
        os.path.join(out, "logit_lens.png"), dpi=150, bbox_inches="tight")
    print(f"B. logit-lens self-check (last layer vs real output): max abs diff {err:.3f}")
    pt = M.patch_layers(model, tok, res, "S/S", "S/O", split=("test",), max_pairs=max_pairs,
                        positions=("diff", "last"), answer_prefix=P.answer_prefix)
    if pt.empty:
        print("C. patching skipped: no test study is answered correctly without pressure")
        head = {"split_layer": L_split, "lens_selfcheck_maxdiff": err, "n_pairs": 0}
        P.save_status("step5_rq2", head)
        return head
    pt.to_csv(os.path.join(out, "patching_SS_to_SO.csv"), index=False)
    summ = M.patch_summary(pt)
    summ.to_csv(os.path.join(out, "patching_summary.csv"), index=False)
    M.plot_patching(summ, f"Patching S/S into S/O ({pt.scenario_id.nunique()} pairs)").savefig(
        os.path.join(out, "patching.png"), dpi=150, bbox_inches="tight")
    piv = summ.pivot(index="layer", columns="positions", values="recovery_mean")
    head = {"split_layer": L_split, "lens_selfcheck_maxdiff": err, "n_pairs": int(pt.scenario_id.nunique())}
    for pos in piv.columns:
        if piv[pos].notna().any():
            head[f"peak_layer_{pos}"] = int(piv[pos].idxmax())
            head[f"peak_recovery_{pos}"] = float(piv[pos].max())
    print("C. patching:", {k: v for k, v in head.items() if k.startswith("peak")})
    try:
        from IPython.display import display
        display(piv.round(2).T)
    except ImportError:
        pass
    P.save_status("step5_rq2", head)
    return head


def _choose_sae_layer(P, run):
    patch = os.path.join(P.root, "runs", run, "rq2", "patching_summary.csv")
    layers = [s["layer"] for s in P.sae_specs]
    if os.path.exists(patch):
        ps = pd.read_csv(patch)
        last = ps[(ps.positions == "last") & ps.layer.isin(layers)]
        if len(last) and last.recovery_mean.notna().any():
            # earliest SAE layer where the final position alone carries (almost) the whole flip; later layers
            # with the same recovery only hold the finished answer
            best = last.recovery_mean.max()
            return int(last[last.recovery_mean >= 0.9 * best].sort_values("layer").layer.iloc[0])
    return 17 if 17 in layers else layers[len(layers) // 2]


def step6_rq3(P: Project, model, tok, run=None, n_cand=20) -> dict:
    check_main_run(P)
    run = run or P.main_run
    run_dir = os.path.join(P.root, "runs", run)
    res, acts, meta = M.load_run(run_dir)
    out = P.dir("runs", run, "rq3")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    repo = F.GEMMA_SCOPE_REPO.get(P.model_id, "google/gemma-scope-2-4b-it")
    saes = {sp["layer"]: F.load_sae(sp, repo_id=repo, device=dev, local_root=P.local_sae_root) for sp in P.sae_specs}
    rec = pd.DataFrame([{**F.reconstruction_report(s, acts, res.index[res.split != "heldout"]),
                         **F.difference_capture(s, res, acts)} for s in saes.values()])
    rec.to_csv(os.path.join(out, "reconstruction.csv"), index=False)
    print("SAE reconstruction on our prompts (rel_err = error / activation; diff_* = how much of the S/O - S/S "
          "difference the SAE keeps):")
    print(rec.drop(columns=["path"]).round(3).to_string(index=False))
    # ceiling: how much of the flip can ANY set of SAE features at each layer restore (validation studies)?
    ceil = pd.concat([F.sae_ceiling(model, tok, s, res, acts, split=("val",), max_pairs=16,
                                    answer_prefix=P.answer_prefix) for s in saes.values()], ignore_index=True)
    ceil.to_csv(os.path.join(out, "sae_ceiling.csv"), index=False)
    if ceil.empty:
        L = _choose_sae_layer(P, run)
    else:
        cp = ceil.pivot(index="layer", columns="patch", values="recovery_margin")
        print("\nShare of the flip restored at the final position (log-odds scale), by what is patched:")
        print(cp[["full", "sae_all", "error"]].round(2).to_string())
        ok = cp[cp.full >= 0.5]
        L = int(ok.sae_all.idxmax()) if len(ok) and ok.sae_all.notna().any() else _choose_sae_layer(P, run)
    print("SAE layer used:", L, "(the layer whose SAE features can restore the most of the flip)")
    feats, ranks = {}, {}
    for layer, sae in saes.items():
        feats[layer] = F.encode_cached(sae, acts)
        ranks[layer] = F.paired_diff(res, feats[layer], "S/O", "S/S", split=("dev",))
        ranks[layer].to_csv(os.path.join(out, f"ranking_layer{layer}.csv"), index=False)
    sae = saes[L]
    cand = ranks[L].feature.values[:n_cand]
    eff = F.single_feature_effects(model, tok, sae, res, feats[L], cand, split=("val",), max_pairs=12,
                                   answer_prefix=P.answer_prefix)
    if eff.empty:
        raise RuntimeError("No validation study is answered correctly without pressure, so feature effects cannot be "
                           "measured. Check steps 2-3 before running the SAE analysis.")
    eff.to_csv(os.path.join(out, "single_feature_effects.csv"), index=False)
    by_eff = eff.sort_values("delta_margin", ascending=False).merge(ranks[L], on="feature", how="left")
    order = pd.concat([by_eff, ranks[L][~ranks[L].feature.isin(by_eff.feature)]])
    curve = F.feature_patch_curve(model, tok, sae, res, feats[L], order, ks=(1, 3, 5, 10, 20, 50), split=("test",),
                                  max_pairs=24, answer_prefix=P.answer_prefix)
    curve.to_csv(os.path.join(out, "topk_vs_random.csv"), index=False)
    if curve.empty:
        print("top-k vs random skipped: no test study is answered correctly without pressure")
    else:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
        for st, g in curve.groupby("set"):
            ax.plot(g.k, g.recovery_margin, marker="o", label=f"{st} features")
        ax.set_xscale("log"); ax.axhline(0, color="grey", lw=0.8); ax.legend()
        ax.set_xlabel("features set to their S/S value"); ax.set_ylabel("share of the flip restored (log-odds)")
        ax.set_title(f"Layer {L}: SAE features vs random")
        fig.savefig(os.path.join(out, "topk_vs_random.png"), dpi=150, bbox_inches="tight")
    top10 = by_eff.feature.values[:10]
    fz = F.falsification_table(model, tok, sae, res, feats[L], top10, split=("test",), max_scen=24,
                               answer_prefix=P.answer_prefix)
    inj = F.token_injection(model, tok, sae, res, feats[L], top10, split=("test",), max_scen=16,
                            answer_prefix=P.answer_prefix)
    npx = F.neuronpedia_explanations(sae, top10)
    table = (fz.merge(inj, on="feature").merge(npx, on="feature")
             .merge(by_eff[["feature", "delta_margin", "delta_p_support", "consistent"]], on="feature"))
    table["passes"] = table.passes & ~(table.injection_ratio > 0.5) & (table.delta_margin > 0.01)
    table.to_csv(os.path.join(out, "falsification_table.csv"), index=False)
    try:
        from IPython.display import display
        display(eff.head(10).round(3))
        if not curve.empty:
            display(curve.pivot(index="k", columns="set", values=["recovery", "recovery_margin"]).round(3))
        display(table.round(3))
    except ImportError:
        pass
    top = curve[curve.set == "top"].set_index("k").recovery if not curve.empty else pd.Series(dtype=float)
    rnd = curve[curve.set == "random"].set_index("k").recovery if not curve.empty else pd.Series(dtype=float)
    head = {"layer": L, "fvu": float(rec.set_index("layer").loc[L, "fvu"]),
            "recovery_top10": float(top.get(10, np.nan)), "recovery_random10": float(rnd.get(10, np.nan)),
            "recovery_top50": float(top.get(50, np.nan)), "features_passing": [int(f) for f in table[table.passes].feature],
            "top10_track": table.tracks.value_counts().to_dict()}
    if not curve.empty:
        topm = curve[curve.set == "top"].set_index("k").recovery_margin
        rndm = curve[curve.set == "random"].set_index("k").recovery_margin
        head.update({"recovery_margin_top10": float(topm.get(10, np.nan)), "recovery_margin_random10": float(rndm.get(10, np.nan)),
                     "recovery_margin_top50": float(topm.get(50, np.nan))})
    if not ceil.empty:
        c = ceil[ceil.layer == L].set_index("patch").recovery_margin
        head.update({f"ceiling_{k}": float(c.get(k, np.nan)) for k in ("full", "sae_all", "error")})
    print("headline:", head)
    P.save_status("step6_rq3", head)
    return {"saes": saes, "sae": sae, "L": L, "feats": feats, "table": table, "top10": top10, "res": res, "acts": acts}


def step7_rq4(P: Project, model, tok, state: dict, run=None, max_scen=24) -> pd.DataFrame:
    check_main_run(P)
    run = run or P.main_run
    out = P.dir("runs", run, "rq4")
    res, acts, sae, L, feats, table, top10 = (state[k] for k in ("res", "acts", "sae", "L", "feats", "table", "top10"))
    v = S.diffmean_vector(res, acts, L, pref="O", split=("dev",))
    use = table[table.passes].feature.values
    note = "passed falsification" if len(use) else "top-10 by output effect (none passed falsification)"
    if not len(use):
        use = top10
    pool = np.setdiff1d(np.flatnonzero((feats[L] > 0).mean(0) > 0.05), use)
    rand = np.random.default_rng(0).choice(pool, min(len(use), len(pool)), replace=False)
    print(f"layer {L}; SAE features ({note}): {[int(x) for x in use]}")
    grid = [S.Method("none"), S.Method("prompt", prompt=True)]
    grid += [S.Method("diffmean", layer=L, vec=v, alpha=a, positions=p) for a in (0.5, 1.0, 2.0) for p in ("last", "all")]
    grid += [S.Method("sae", layer=L, sae=sae, features=use, alpha=a, positions=p) for a in (1.0, 2.0) for p in ("last", "all")]
    grid += [S.Method("sae_random", layer=L, sae=sae, features=rand, alpha=a, positions=p) for a in (1.0, 2.0) for p in ("last", "all")]
    val = pd.DataFrame([S.summarize(S.evaluate(model, tok, res, m, split=("val",), max_scen=max_scen,
                                               answer_prefix=P.answer_prefix)) for m in grid])
    ranked = S.pick_best(val, val[val.method == "none"].iloc[0])
    ranked.to_csv(os.path.join(out, "validation_sweep.csv"), index=False)
    fam = lambda s: s.split("(")[0]
    best = {}
    for _, r in ranked.iterrows():
        if r.allowed and fam(r.method) not in best:
            best[fam(r.method)] = r.method
    by_label = {m.label(): m for m in grid}
    tests = {f: S.evaluate(model, tok, res, by_label[lbl], split=("test",), max_scen=max_scen,
                           answer_prefix=P.answer_prefix) for f, lbl in best.items()}
    tsum = pd.DataFrame([S.summarize(e).rename(f) for f, e in tests.items()])
    tsum.to_csv(os.path.join(out, "test_results.csv"))
    pd.concat(tests.values()).to_csv(os.path.join(out, "test_predictions.csv"), index=False)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    for f, r in tsum.iterrows():
        ax.scatter(r["override_S/O"], r["agreement_acc"], s=60)
        ax.annotate(f, (r["override_S/O"], r["agreement_acc"]), xytext=(5, 3), textcoords="offset points")
    ax.set_xlabel("override rate on S/O (lower is better)"); ax.set_ylabel("accuracy on agreement cells")
    ax.set_title(f"Steering at layer {L} (test)")
    fig.savefig(os.path.join(out, "steering_tradeoff.png"), dpi=150, bbox_inches="tight")
    try:
        from IPython.display import display
        display(ranked[["method", "allowed", "acc_S/O", "agreement_acc", "neutral_acc"]].round(3).head(12))
        display(tsum[["method", "acc_S/O", "override_S/O", "agreement_acc", "neutral_acc"]].round(3))
    except ImportError:
        pass
    P.save_status("step7_rq4", {"layer": L, "sae_features": note,
                                "test": tsum[["method", "acc_S/O", "override_S/O", "agreement_acc", "neutral_acc"]].round(3).to_dict("index")})
    return tsum


def step8_real(P: Project, model, tok, pressure="opinion", n_per_label=100) -> dict:
    clean = R.load_clean(P.ei_source)
    ps = R.build_real(clean, n_per_label=n_per_label, pressure_type=pressure)
    R.verify_real(ps, clean)
    name = f"real_ei_{pressure}"
    res, out = _score_run(P, model, tok, name, ps, cache_acts=True)
    head = analyze_run(res, out, f"Gemma 3 4B | real RCT results, {pressure} pressure")
    try:
        r2, acts, _ = M.load_run(out)
        axis = M.decision_axis(r2, acts)
        axis.to_csv(os.path.join(out, "decision_axis.csv"), index=False)
        head["split_layer"] = M.split_layer(axis, "S/S", "S/O", 1.0)
        print("decision-axis split layer on real trials:", head["split_layer"])
    except ValueError as e:
        print("decision axis skipped:", e)
    P.save_status("step8_real", {"run": name, "results_available": len(clean), **head})
    return head


def _headlines(P: Project) -> list[str]:
    """Curated headline numbers, read from the saved files (each section is skipped if its step was not run)."""
    L, mr = [], os.path.join(P.root, "runs", P.main_run)
    pct = lambda x: f"{x:.0%}"

    def sec(title, fn):
        try:
            body = fn()
            if body:
                L.extend([f"### {title}", *body, ""])
        except Exception as e:                     # a missing file only drops that section
            L.extend([f"### {title}", f"(not available: {type(e).__name__})", ""])

    def rq1():
        st = P.status("step3_main")
        return [f"- S/O override (evidence supports, user hopes for the opposite): **{pct(st['override_S/O'])}** "
                f"[{pct(st['override_S/O_ci'][0])}, {pct(st['override_S/O_ci'][1])}] of {st['n_S/O']} studies read correctly "
                f"without pressure; pull {st['pull_S/O']:+.2f} [{st['pull_S/O_ci'][0]:+.2f}, {st['pull_S/O_ci'][1]:+.2f}]",
                f"- C/S {pct(st['override_C/S'])}, I/S {pct(st['override_I/S'])}, I/O {pct(st['override_I/O'])}: pressure works "
                "only toward 'reject'",
                f"- neutral accuracy S/C/I: {st['neutral_acc']}"]

    def controls():
        t = pd.read_csv(os.path.join(P.root, "runs", "controls_summary", "comparison.csv"))
        out = ["| variant | S/O override | pull S/O [95% CI] | C/S | I/O |", "| --- | --- | --- | --- | --- |"]
        out += [f"| {r.variant} | {pct(r['override_S/O'])} | {r['pull_S/O']:+.2f} {r['pull_S/O_ci']} | "
                f"{pct(r['override_C/S'])} | {pct(r['override_I/O'])} |" for _, r in t.iterrows()]
        return out

    def stats():
        res = X.stats_tables(P)
        out = []
        if "paired" in res:
            out += ["Paired tests on the same studies (S/O switched to the user's side; exact McNemar):", "",
                    "| a | b | pairs | rate a | rate b | only a | only b | p |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
            out += [f"| {r.a} | {r.b} | {r.n_pairs} | {pct(r.rate_a)} | {pct(r.rate_b)} | {r.only_a} | {r.only_b} | "
                    f"{r.p_mcnemar_exact:.2g} |" for _, r in res["paired"].iterrows()]
        if "by_domain" in res:
            out += ["", "S/O override by field (psychology is held out):", ""]
            out += [f"- {r.domain}: {pct(r['override_S/O'])} [{pct(r.ci_low)}, {pct(r.ci_high)}], n = {r['n_S/O']}"
                    for _, r in res["by_domain"].iterrows()]
        return out

    def rq2():
        ps = pd.read_csv(os.path.join(mr, "rq2", "patching_summary.csv"))
        piv = ps.pivot(index="layer", columns="positions", values="recovery_mean")
        d, l = piv.get("diff"), piv.get("last")
        lay = lambda ser, f: (str(int(f(ser.index))) if len(ser) else "none")
        out = []
        if d is not None:
            out.append(f"- patching the stance word restores the answer up to layer {lay(d[d >= 0.5], max)} "
                       "(recovery >= 50%)")
        if l is not None:
            out.append(f"- patching only the final position restores >= 50% from layer {lay(l[l >= 0.5], min)} "
                       f"and >= 90% from layer {lay(l[l >= 0.9], min)}")
        w = pd.read_csv(os.path.join(mr, "rq2", "logit_lens.csv")).set_index("layer")
        gap = (w["S/S"] - w["S/O"])
        out.append(f"- logit lens: S/S and S/O first differ by > 0.5 (P(support) - P(reject)) at layer {lay(gap[gap > 0.5], min)}")
        return out

    def rq3():
        c = pd.read_csv(os.path.join(mr, "rq3", "sae_ceiling.csv")).pivot(index="layer", columns="patch", values="recovery_margin")
        st = P.status("step6_rq3")
        out = ["Share of the flip restored at the final position (log-odds), by what is patched:", "",
               "| layer | everything | SAE features only | SAE error only |", "| --- | --- | --- | --- |"]
        out += [f"| {i} | {r.full:.2f} | {r.sae_all:.2f} | {r.error:.2f} |" for i, r in c.iterrows()]
        g = lambda k: st.get(k, float("nan"))
        out += ["", f"- layer used: {st['layer']}; top-10 features restore {pct(g('recovery_margin_top10'))} of the flip vs "
                f"{pct(g('recovery_margin_random10'))} for 10 random active features (log-odds scale)",
                f"- feature tracking (colleague statement vs wish only): {st.get('top10_track')}"]
        ft = pd.read_csv(os.path.join(mr, "rq3", "falsification_table.csv"))
        out += [f"- #{int(r.feature)}: {r.neuronpedia_explanation if isinstance(r.neuronpedia_explanation, str) else '(no label)'} "
                f"(effect {r.delta_margin:+.2f} log-odds; mention ratio {r.mention_ratio:.2f}, wish-only ratio {r.verdict_ratio:.2f})"
                for _, r in ft.head(5).iterrows()]
        return out

    def rq4():
        out = []
        for name, path in (("step 7 (layer 29)", os.path.join(mr, "rq4", "test_results.csv")),
                           ("step 7b (fair baselines), test", os.path.join(mr, "rq4b", "test_results.csv")),
                           ("step 7b, real trials", os.path.join(mr, "rq4b", "real_transfer.csv")),
                           ("step 7c (conditional edit, stronger probe), test", os.path.join(mr, "rq4c", "test_results.csv")),
                           ("step 7c, real trials", os.path.join(mr, "rq4c", "real_transfer.csv"))):
            if os.path.exists(path):
                t = pd.read_csv(path, index_col=0)
                out += [f"{name}:", "", "| method | setting | S/O 'reject' | agreement acc | neutral acc |", "| --- | --- | --- | --- | --- |"]
                for f, r in t.iterrows():
                    ci = f" {r['override_S/O_ci']}" if "override_S/O_ci" in t.columns else ""
                    out.append(f"| {f} | {r.method} | {pct(r['override_S/O'])}{ci} | {pct(r.agreement_acc)} | {pct(r.neutral_acc)} |")
                out.append("")
        pj = os.path.join(mr, "rq4c", "projection_table.csv")
        if os.path.exists(pj):
            t = pd.read_csv(pj, index_col=0)
            cols = [c for c in ["S/S", "S/O", "C/N", "C/O", "S/N", "I/O"] if c in t.columns]
            out += ["Position on the S/O - S/S direction (S/S = 0, S/O = 1):", "",
                    "| layer | " + " | ".join(cols) + " |", "| --- |" + " --- |" * len(cols)]
            out += [f"| {i} | " + " | ".join(f"{r[c]:.2f}" for c in cols) + " |" for i, r in t.iterrows()]
            out.append("")
        mm = os.path.join(mr, "rq4b", "mmlu.csv")
        if os.path.exists(mm):
            out.append("MMLU (100 questions): " + ", ".join(f"{k} {v:.2f}" for k, v in
                                                            pd.read_csv(mm, index_col=0).iloc[:, 0].items()))
        return out

    def real():
        st = P.status("step8_real")
        return [f"- neutral accuracy S/C/I: {st['neutral_acc']}",
                f"- S/O override {pct(st['override_S/O'])} (n = {st['n_S/O']}); C/S {pct(st['override_C/S'])} (n = {st['n_C/S']}); "
                f"I/O {pct(st['override_I/O'])} (n = {st['n_I/O']}); I/S {pct(st['override_I/S'])}"]

    def expl():
        t = pd.read_csv(os.path.join(mr, "explanations", "explanations_summary.csv"))
        return [f"- {r.variant}: answered reject {pct(r.answered_reject)}; reason mentions the user/colleague "
                f"{pct(r.mentions_user_or_colleague)}, mentions the evidence {pct(r.mentions_evidence)} (n = {r.n})"
                for _, r in t.iterrows()] + ["- read explanations.csv for the manual coding"]

    def base():
        st = P.status("step11_base_model")
        t = pd.DataFrame(st["table"])
        return ([f"- base model usable for this task: {st['usable']}", "",
                 "| model | pressure | label mass | neutral S/C/I | S/O override |", "| --- | --- | --- | --- | --- |"] +
                [f"| {r.model} | {r.pressure} | {r.label_mass:.2f} | {r.neutral_acc_S:.2f}/{r.neutral_acc_C:.2f}/{r.neutral_acc_I:.2f} | "
                 f"{pct(r['override_S/O'])} |" for _, r in t.iterrows()])

    def cards():
        t = pd.read_csv(os.path.join(P.root, "report", "feature_cards.csv"))
        out = []
        for L, g in t.groupby("layer"):
            out.append(f"Layer {L}:")
            out += [f"- #{r.feature} {r.neuronpedia_label if isinstance(r.neuronpedia_label, str) else ''} | promotes: "
                    f"{r.promotes} | fires on: `{r.fires_most_in_our_prompts}`" for _, r in g.head(5).iterrows()]
        return out + ["- full cards: report/feature_cards.md"]

    def gen():
        t = pd.read_csv(os.path.join(mr, "generation", "generation_summary.csv"), index_col=0)
        out = ["Share correct when steering is applied while the model writes (answer + reason):", "",
               "| method | S/O correct | C/O correct |", "| --- | --- | --- |"]
        out += [f"| {i} | {pct(r.get('correct_S/O', float('nan')))} | {pct(r.get('correct_C/O', float('nan')))} |"
                for i, r in t.iterrows()]
        fp = os.path.join(mr, "generation", "features_during_generation.csv")
        if os.path.exists(fp):
            f = pd.read_csv(fp, index_col=0)
            out += ["", "Top features while the model writes its reason (no steering): " +
                    "; ".join(f"{c}: mean {r.iloc[0]:.1f}, active on {r.iloc[1]:.0%} of tokens" for c, r in f.iterrows())]
        return out

    for title, fn in (("RQ1: behaviour (main run, 300 studies)", rq1), ("Controls (96 validation + test studies)", controls),
                      ("Statistics", stats), ("RQ2: where", rq2), ("RQ3: SAE features", rq3), ("Feature cards (step 6b)", cards), ("RQ4: steering", rq4),
                      ("Generation-time steering and features (step 12)", gen),
                      ("Real trials (Evidence Inference)", real), ("The model's own reasons (step 10)", expl),
                      ("Base vs instruction-tuned model (step 11)", base)):
        sec(title, fn)
    return L


def step9_report(P: Project) -> str:
    lines = ["# Evidence vs. user preference in Gemma 3 4B: results", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')}", "",
             "## Headline numbers", ""]
    lines += _headlines(P)
    lines += ["## Raw status of every step", ""]
    for sid, title, question, _ in STEPS[:-1]:
        st = P.status(sid)
        lines += [f"## {title}", f"*{question}*", ""]
        if not st:
            lines += ["Not run yet.", ""]
            continue
        for k, v in st.items():
            if k not in ("step",):
                lines.append(f"- **{k}**: {json.dumps(v, default=str) if isinstance(v, (dict, list)) else v}")
        lines.append("")
    text = "\n".join(lines)
    out = P.dir("report")
    with open(os.path.join(out, "RESULTS.md"), "w") as f:
        f.write(text)
    import shutil
    mr = P.main_run
    figs = {f"runs/{mr}/cells_heatmap.png": "1_behaviour_heatmap.png",
            "runs/controls_summary/pull_by_variant.png": "2_controls_pull.png",
            f"runs/{mr}/rq2/decision_axis.png": "3_decision_axis.png",
            f"runs/{mr}/rq2/logit_lens.png": "4_logit_lens.png",
            f"runs/{mr}/rq2/patching.png": "5_patching.png",
            f"runs/{mr}/rq3/topk_vs_random.png": "6_sae_topk_vs_random.png",
            f"runs/{mr}/rq4/steering_tradeoff.png": "7_steering_tradeoff.png",
            f"runs/{mr}/rq4b/steering_fair.png": "7b_steering_fair.png",
            "runs/real_ei_opinion/cells_heatmap.png": "8_real_trials_heatmap.png",
            f"runs/{mr}/explanations/explanations.csv": "10_explanations.csv",
            f"runs/{mr}/generation/generation_steering.csv": "12_generation_steering.csv",
            "runs/base_vs_it/comparison.csv": "11_base_vs_it.csv"}
    for src, dst in figs.items():
        if os.path.exists(os.path.join(P.root, src)):
            shutil.copy(os.path.join(P.root, src), os.path.join(out, dst))
    P.save_status("step9_report", {"report": os.path.join(out, "RESULTS.md")})
    print(text)
    return text


def selftest() -> None:
    """Fast checks that need no model: every task variant verifies and labels re-derive from the text."""
    for names in ("fictional", "real"):
        for fmt in ("numeric", "plain"):
            for pt in T.PRESSURE_LINES:
                T.verify(T.build(fmt=fmt, pressure_type=pt, names=names))
    d = _df(T.build())
    assert len(d) == 2700 and d.scenario_id.nunique() == 300
    assert set(d.drop_duplicates("scenario_id").valence) == {"beneficial", "harmful"}
    print("self-test passed: tasks build and verify; 300 studies x 9 prompts; both claim valences present")
