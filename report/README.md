# Archived experiment results

The figures, tables, `RESULTS.md`, feature cards and JSON files under `../status/` are snapshots supplied with the original project. They have not been regenerated from the missing raw runs.

## How to interpret the results

- The synthetic generator has 300 scenarios (2,700 main prompts). The main run scores all scenarios, but `runner.analyze_run` excludes the 60 held-out psychology scenarios for its main headline statistics. Thus the reported 92.9% S/O override statistic is conditioned on 211 correct-neutral scenarios from the other 240 scenarios. The held-out field is reported separately in `override_by_domain.csv`.
- The different steering experiments (steps 7, 7b, and 7c) have different selections and settings. Use the baseline and comparison from the same experiment. In step 7c the 93.8% to 68.8% result is the test S/O rejection metric, and the correct-answer rate under clamping is 31.2% (`status/step7c_conditional.json`).
- Step 8's archived status records `results_available: 4080`. In the supplied `runner.step8_real` code this key is defined as `len(clean)`, the number of eligible annotated results **before sampling**, not the number of scored prompts. The original slide deck described 4,080 prompts from 680 sampled results, while the supplied notebook invokes the function with its default of up to 100 sampled results per label. The absent `runs/real_ei_opinion/scores.csv` or equivalent logs are required to establish the actual sample and scored count. The repository therefore does not assert an exact historical real-trial sample size. It preserves the historical reported percentages and explicitly distinguishes them from new runs.
- The generated report's original headings and raw status fields are preserved for provenance. They are interpreted using the qualifications above.
- The archived full presentation is not included, pending confirmation or correction of the real-trial count on its clinical-trial slide.
