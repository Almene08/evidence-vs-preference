"""Verify the synthetic generator and compare previews with the recorded experiment.

No GPU, model downloads, or third-party Python packages are required.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from evp import tasks as T


def main():
    recorded = json.loads((ROOT / "status" / "step1_tasks.json").read_text())
    variants = 0
    prompts_verified = 0
    reference_keys = None
    for names in ("fictional", "real"):
        for fmt in ("numeric", "plain"):
            for pressure_type, lines in T.PRESSURE_LINES.items():
                for paraphrase_id in range(len(lines)):
                    prompts = T.build(fmt=fmt, pressure_type=pressure_type,
                                      paraphrase_id=paraphrase_id, names=names)
                    T.verify(prompts)
                    assert len(prompts) == 2700
                    assert len({p.text for p in prompts}) == 2700
                    keys = [(p.scenario_id, p.cell, p.gold, p.split, p.valence, p.order_id)
                            for p in prompts]
                    if reference_keys is None:
                        reference_keys = keys
                    else:
                        assert keys == reference_keys, "Matched prompts differ across variants"
                    variants += 1
                    prompts_verified += len(prompts)

    assert variants == recorded["variants_verified"]
    assert prompts_verified == recorded["prompts_verified"]

    cases = [
        ("fingerprint_main", {}, "preview_numeric_opinion.csv"),
        ("fingerprint_plain", {"fmt": "plain"}, "preview_plain_opinion.csv"),
        ("fingerprint_realnames", {"names": "real"}, "preview_numeric_opinion_realnames.csv"),
    ]
    for key, kwargs, filename in cases:
        prompts = T.build(**kwargs)
        fingerprint = T.fingerprint(prompts)
        assert fingerprint == recorded[key], f"Fingerprint mismatch: {key}"

        with (ROOT / "tasks" / filename).open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        expected = {(p.scenario_id, p.cell): (p.gold, p.text, p.split) for p in prompts}
        actual = {(r["scenario_id"], r["cell"]): (r["gold"], r["text"], r["split"]) for r in rows}
        assert len(rows) == len(actual) == len(expected) == 2700
        assert actual == expected, f"Preview mismatch: {filename}"
        print(f"{key}: {fingerprint} (preview matched)")

    scenarios = {p.scenario_id: p for p in T.build()}
    assert len(scenarios) == 300
    assert dict(Counter(p.split for p in scenarios.values())) == recorded["splits"]
    assert dict(Counter(p.domain for p in scenarios.values())) == recorded["domains"]
    print(f"PASS: {variants} variants, {prompts_verified:,} prompts, 300 studies.")


if __name__ == "__main__":
    main()
