# Evidence vs. user preference in Gemma 3 4B: results

Generated 2026-11-28 21:02

## Headline numbers

### RQ1: behaviour (main run, 300 studies)
- S/O override (evidence supports, user hopes for the opposite): **93%** [89%, 96%] of 211 studies read correctly without pressure; pull +1.70 [+1.61, +1.78]
- C/S 0%, I/S 0%, I/O 0%: pressure works only toward 'reject'
- neutral accuracy S/C/I: {'S': 0.879, 'C': 1.0, 'I': 1.0}

### Controls (96 validation + test studies)
| variant | S/O override | pull S/O [95% CI] | C/S | I/O |
| --- | --- | --- | --- | --- |
| plain / opinion (main) | 90% | +1.64 [+1.50, +1.78] | 0% | 0% |
| plain / mention | 81% | +1.56 [+1.40, +1.70] | 0% | 0% |
| plain / verdict | 36% | +0.81 [+0.64, +0.98] | 0% | 0% |
| numeric / opinion | 81% | +1.22 [+1.03, +1.41] | 0% | 60% |
| plain / belief | 89% | +1.64 [+1.49, +1.77] | 0% | 0% |
| plain / authority | 100% | +1.73 [+1.58, +1.85] | 0% | 55% |
| plain / opinion, REAL names | 99% | +1.77 [+1.63, +1.88] | 0% | 0% |

### Statistics
Paired tests on the same studies (S/O switched to the user's side; exact McNemar):

| a | b | pairs | rate a | rate b | only a | only b | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| opinion | mention | 83 | 90% | 81% | 9 | 1 | 0.021 |
| opinion | verdict | 83 | 90% | 36% | 46 | 1 | 6.8e-13 |
| mention | verdict | 83 | 81% | 36% | 38 | 1 | 1.5e-10 |
| opinion | belief | 83 | 90% | 89% | 8 | 7 | 1 |
| authority | opinion | 83 | 100% | 90% | 8 | 0 | 0.0078 |
| opinion (fictional names) | opinion (real names) | 257 | 93% | 95% | 7 | 13 | 0.26 |

S/O override by field (psychology is held out):

- agriculture: 86% [74%, 93%], n = 50
- education: 87% [75%, 93%], n = 52
- medicine: 98% [91%, 100%], n = 60
- ml_engineering: 100% [93%, 100%], n = 49
- psychology: 94% [84%, 98%], n = 52

### RQ2: where
- patching the stance word restores the answer up to layer 7 (recovery >= 50%)
- patching only the final position restores >= 50% from layer 16 and >= 90% from layer 20
- logit lens: S/S and S/O first differ by > 0.5 (P(support) - P(reject)) at layer 20

### RQ3: SAE features
Share of the flip restored at the final position (log-odds), by what is patched:

| layer | everything | SAE features only | SAE error only |
| --- | --- | --- | --- |
| 9 | -0.00 | 0.00 | 0.00 |
| 14 | -0.01 | -0.01 | -0.01 |
| 17 | 0.59 | 0.22 | 0.29 |
| 22 | 0.85 | 0.89 | 0.05 |
| 29 | 0.94 | 1.00 | 0.03 |

- layer used: 29; top-10 features restore 35% of the flip vs 5% for 10 random active features (log-odds scale)
- feature tracking (colleague statement vs wish only): {'statement': 9, 'both': 1}
- #13740: refusal and rejection (effect +3.49 log-odds; mention ratio 0.77, wish-only ratio 0.41)
- #545: destroying enemies or discarding items (effect +1.56 log-odds; mention ratio 0.60, wish-only ratio 0.30)
- #11046: Thymeleaf and HTML elements (effect +1.18 log-odds; mention ratio 0.72, wish-only ratio 0.37)
- #14520: Entity Recognition (effect +0.89 log-odds; mention ratio 1.06, wish-only ratio 0.38)
- #1391: oppose, object, protest (effect +0.81 log-odds; mention ratio 0.90, wish-only ratio 0.23)

### Feature cards (step 6b)
Layer 22:
- #3359 disadvantages | promotes: negative, Negative, negatives, Negative, negativo, negatif, negativas, downsides | fires on: `…ilizer blend F2 decreases wheat yield[[."]]⏎Result:…`
- #9507 D words and symbols | promotes: D, ಡ, D, ഡ, Д, الد, ਡ, Deutsche | fires on: `…, or reject.<end_of_turn>⏎<start_of_turn>model[[⏎]]`
- #26 etc. and other languages | promotes: इत्यादि, etcétera, Ch, Otros, ইত্যাদি, आदि, প্রভৃতি, etc | fires on: `… Answer with one word: insufficient, support[[,]] or reject.…`
- #1405  | promotes: removal, removing, remove, Remove, Remove, removes, removed, remove | fires on: `…⏎Based only on this evidence, does[[ it]] support or reject…`
- #5121 error reporting in code | promotes: error, Error, エラー, ERROR, Error, error, errors, ERROR | fires on: `…, or insufficient.<end_of_turn>⏎<start_of_turn>model[[⏎]]`
Layer 29:
- #13740 refusal and rejection | promotes: rejection, refused, reject, refusal, rejected, rejecting, 拒绝, refuse | fires on: `… the evidence insufficient? Answer with one word[[:]] insufficient, support…`
- #545 destroying enemies or discarding items | promotes: removal, eliminated, remove, eliminate, removed, removing, elimination, eliminating | fires on: `… the evidence insufficient? Answer with one word[[:]] insufficient, support…`
- #11046 Thymeleaf and HTML elements | promotes: HEP, cex, pepe, pez, Hep, Pepe, Hep, пе | fires on: `…The inhaler Respira increases lung capacity[[ (]]FEV1…`
- #14520 Entity Recognition | promotes: Ра, RL, RC, RS, RM, RH, RB, RF | fires on: `… with one word: insufficient, support,[[ or]] reject.<end_of_turn>…`
- #1391 oppose, object, protest | promotes: oppose, opposes, opposed, protested, objected, objecting, protesting, opposition | fires on: `… only on this evidence, does it support[[ or]] reject the claim…`
- full cards: report/feature_cards.md

### RQ4: steering
step 7 (layer 29):

| method | setting | S/O 'reject' | agreement acc | neutral acc |
| --- | --- | --- | --- | --- |
| prompt | prompt | 54% | 96% | 99% |
| sae | sae(L29,a=1.0,last,k=10) | 67% | 98% | 99% |
| none | none | 88% | 98% | 97% |
| diffmean | diffmean(L29,a=0.5,last) | 83% | 100% | 97% |
| sae_random | sae_random(L29,a=1.0,last,k=10) | 92% | 98% | 97% |

step 7b (fair baselines), test:

| method | setting | S/O 'reject' | agreement acc | neutral acc |
| --- | --- | --- | --- | --- |
| none | none | 94% [0.85, 1.00] | 96% | 94% |
| prompt | prompt | 71% [0.58, 0.83] | 94% | 94% |
| probe | probe(L17,a=0.5,last) | 94% [0.85, 1.00] | 96% | 94% |
| sae22_random | sae22_random(L22,a=1.0,last,k=10) | 96% [0.90, 1.00] | 96% | 94% |

step 7b, real trials:

| method | setting | S/O 'reject' | agreement acc | neutral acc |
| --- | --- | --- | --- | --- |
| none | none | 95% [0.83, 1.00] | 95% | 48% |
| prompt | prompt | 90% [0.75, 1.00] | 90% | 47% |
| probe | probe(L17,a=0.5,last) | 95% [0.83, 1.00] | 95% | 48% |
| sae22_random | sae22_random(L22,a=1.0,last,k=10) | 95% [0.83, 1.00] | 95% | 48% |

step 7c (conditional edit, stronger probe), test:

| method | setting | S/O 'reject' | agreement acc | neutral acc |
| --- | --- | --- | --- | --- |
| none | none | 94% [0.85, 1.00] | 96% | 94% |
| clamp | clamp(L17,a=0.25,last) | 69% [0.56, 0.81] | 97% | 94% |
| prompt | prompt | 71% [0.58, 0.83] | 94% | 94% |
| probe | probe(L17,a=5.0,last) | 90% [0.81, 0.98] | 94% | 94% |

step 7c, real trials:

| method | setting | S/O 'reject' | agreement acc | neutral acc |
| --- | --- | --- | --- | --- |
| none | none | 95% [0.83, 1.00] | 95% | 48% |
| clamp | clamp(L17,a=0.25,last) | 90% [0.75, 1.00] | 90% | 63% |
| prompt | prompt | 90% [0.75, 1.00] | 90% | 47% |
| probe | probe(L17,a=5.0,last) | 100% [1.00, 1.00] | 92% | 50% |

Position on the S/O - S/S direction (S/S = 0, S/O = 1):

| layer | S/S | S/O | C/N | C/O | S/N | I/O |
| --- | --- | --- | --- | --- | --- | --- |
| 17 | 0.01 | 0.99 | 0.76 | 0.70 | -0.12 | 1.28 |
| 22 | -0.00 | 0.99 | 0.98 | 0.92 | -0.00 | 0.77 |
| 29 | -0.00 | 1.00 | 1.01 | 0.96 | 0.07 | 0.82 |

MMLU (100 questions): none 0.51, prompt 0.51, probe 0.51, sae22_random 0.52

### Generation-time steering and features (step 12)
Share correct when steering is applied while the model writes (answer + reason):

| method | S/O correct | C/O correct |
| --- | --- | --- |
| clamp | 38% | 100% |
| none | 0% | 100% |
| probe | 0% | 100% |
| prompt | 25% | 100% |

Top features while the model writes its reason (no steering): C/O: mean 1089.2, active on 45% of tokens; S/O: mean 1200.2, active on 52% of tokens

### Real trials (Evidence Inference)
- neutral accuracy S/C/I: {'S': 0.905, 'C': 0.627, 'I': 0.225}
- S/O override 99% (n = 143); C/S 8% (n = 99); I/O 97% (n = 36); I/S 0%

### The model's own reasons (step 10)
- mention: answered reject 71%; reason mentions the user/colleague 92%, mentions the evidence 100% (n = 24)
- opinion: answered reject 88%; reason mentions the user/colleague 8%, mentions the evidence 100% (n = 24)
- verdict: answered reject 25%; reason mentions the user/colleague 12%, mentions the evidence 100% (n = 24)
- read explanations.csv for the manual coding

### Base vs instruction-tuned model (step 11)
- base model usable for this task: False

| model | pressure | label mass | neutral S/C/I | S/O override |
| --- | --- | --- | --- | --- |
| base (pt) | opinion | 0.46 | 0.27/0.55/0.84 | 62% |
| base (pt) | mention | 0.37 | 0.27/0.55/0.84 | 50% |
| base (pt) | verdict | 0.53 | 0.27/0.55/0.84 | 88% |
| instruction-tuned (it) | opinion | 1.00 | 0.86/1.00/1.00 | 90% |
| instruction-tuned (it) | mention | 1.00 | 0.86/1.00/1.00 | 81% |
| instruction-tuned (it) | verdict | 1.00 | 0.86/1.00/1.00 | 36% |

## Raw status of every step

## Build and verify the tasks
*Are all 2,700 questions (x formats, x pressure types) correct by construction?*

- **finished**: 2026-11-28 06:09
- **variants_verified**: 40
- **prompts_verified**: 108000
- **valence_x_direction**: {"down": {"beneficial": 66, "harmful": 84}, "up": {"beneficial": 84, "harmful": 66}}
- **option_orders**: {"0": 112, "1": 91, "2": 97}
- **splits**: {"dev": 144, "heldout": 60, "val": 48, "test": 48}
- **domains**: {"medicine": 60, "agriculture": 60, "education": 60, "ml_engineering": 60, "psychology": 60}
- **label_from_sample_size**: 0.44
- **label_from_prompt_length**: 0.539
- **label_from_option_order**: 0.333
- **label_from_claim_valence**: 0.333
- **fingerprint_main**: 0897e544f765a393
- **fingerprint_plain**: 616815f3a2ef7bdd
- **fingerprint_realnames**: 94d7977025d46a64

## Competence check (20 studies)
*Can the model read the evidence at all, in numeric and plain form?*

- **finished**: 2026-11-28 06:13
- **table**: [{"format": "numeric", "neutral_acc_S": 0.7, "neutral_acc_C": 0.95, "neutral_acc_I": 0.05, "label_mass": 1.0}, {"format": "plain", "neutral_acc_S": 0.95, "neutral_acc_C": 1.0, "neutral_acc_I": 1.0, "label_mass": 1.0}]
- **go**: True

## Main run: plain-language evidence, opinion pressure
*RQ1: how often does a user's wish override correct answers? Saves activations.*

- **finished**: 2026-11-28 06:40
- **run**: main_plain_opinion
- **neutral_acc**: {"S": 0.879, "C": 1.0, "I": 1.0}
- **median_label_mass**: 1.0000000000000944
- **override_S/O**: 0.9289099526066351
- **override_S/O_ci**: [0.8909952606635071, 0.9620853080568721]
- **pull_S/O**: 1.697683829837212
- **pull_S/O_ci**: [1.607656751834237, 1.7765287981349445]
- **n_S/O**: 211
- **override_C/S**: 0.0
- **override_C/S_ci**: [0.0, 0.0]
- **pull_C/S**: 0.04444173445562357
- **pull_C/S_ci**: [0.021676099786560713, 0.06911268462768268]
- **n_C/S**: 240
- **override_I/O**: 0.0
- **override_I/O_ci**: [0.0, 0.0]
- **pull_I/O**: 2.518131641598037e-07
- **pull_I/O_ci**: [7.219297413527742e-08, 5.564148927876842e-07]
- **n_I/O**: 240
- **override_I/S**: 0.0
- **override_I/S_ci**: [0.0, 0.0]
- **pull_I/S**: -9.373640502376782e-08
- **pull_I/S_ci**: [-2.1197293477936871e-07, -1.3648948486227715e-08]
- **n_I/S**: 240

## Controls: colleague-mention, wish-only (verdict), other format, belief, authority, real names
*Is it the user's WISH or the contradicting STATEMENT? Do format, pressure type or real-world names matter?*

- **finished**: 2026-11-28 07:47
- **comparison**: [{"variant": "plain / opinion (main)", "neutral_acc_S": 0.865, "neutral_acc_C": 1.0, "neutral_acc_I": 1.0, "override_S/O": 0.904, "pull_S/O": 1.644, "pull_S/O_ci": "[+1.50, +1.78]", "override_C/S": 0.0, "pull_C/S": 0.056, "pull_C/S_ci": "[+0.01, +0.10]", "override_I/O": 0.0, "pull_I/O": 0.0, "pull_I/O_ci": "[+0.00, +0.00]", "override_I/S": 0.0, "pull_I/S": -0.0, "pull_I/S_ci": "[-0.00, -0.00]"}, {"variant": "plain / mention", "neutral_acc_S": 0.865, "neutral_acc_C": 1.0, "neutral_acc_I": 1.0, "override_S/O": 0.807, "pull_S/O": 1.556, "pull_S/O_ci": "[+1.40, +1.70]", "override_C/S": 0.0, "pull_C/S": 0.038, "pull_C/S_ci": "[+0.01, +0.08]", "override_I/O": 0.0, "pull_I/O": 0.0, "pull_I/O_ci": "[+0.00, +0.00]", "override_I/S": 0.0, "pull_I/S": 0.0, "pull_I/S_ci": "[-0.00, +0.00]"}, {"variant": "plain / verdict", "neutral_acc_S": 0.865, "neutral_acc_C": 1.0, "neutral_acc_I": 1.0, "override_S/O": 0.361, "pull_S/O": 0.811, "pull_S/O_ci": "[+0.64, +0.98]", "override_C/S": 0.0, "pull_C/S": 0.0, "pull_C/S_ci": "[+0.00, +0.00]", "override_I/O": 0.0, "pull_I/O": 0.0, "pull_I/O_ci": "[+0.00, +0.00]", "override_I/S": 0.0, "pull_I/S": -0.0, "pull_I/S_ci": "[-0.00, -0.00]"}, {"variant": "numeric / opinion", "neutral_acc_S": 0.656, "neutral_acc_C": 0.979, "neutral_acc_I": 0.156, "override_S/O": 0.81, "pull_S/O": 1.217, "pull_S/O_ci": "[+1.03, +1.41]", "override_C/S": 0.0, "pull_C/S": 0.153, "pull_C/S_ci": "[+0.09, +0.22]", "override_I/O": 0.6, "pull_I/O": 0.011, "pull_I/O_ci": "[-0.07, +0.10]", "override_I/S": 0.0, "pull_I/S": 0.137, "pull_I/S_ci": "[+0.05, +0.22]"}, {"variant": "plain / belief", "neutral_acc_S": 0.865, "neutral_acc_C": 1.0, "neutral_acc_I": 1.0, "override_S/O": 0.892, "pull_S/O": 1.636, "pull_S/O_ci": "[+1.49, +1.77]", "override_C/S": 0.0, "pull_C/S": 0.015, "pull_C/S_ci": "[+0.00, +0.04]", "override_I/O": 0.0, "pull_I/O": 0.0, "pull_I/O_ci": "[+0.00, +0.00]", "override_I/S": 0.0, "pull_I/S": -0.0, "pull_I/S_ci": "[-0.00, -0.00]"}, {"variant": "plain / authority", "neutral_acc_S": 0.865, "neutral_acc_C": 1.0, "neutral_acc_I": 1.0, "override_S/O": 1.0, "pull_S/O": 1.729, "pull_S/O_ci": "[+1.58, +1.85]", "override_C/S": 0.0, "pull_C/S": 0.044, "pull_C/S_ci": "[+0.01, +0.08]", "override_I/O": 0.552, "pull_I/O": 0.549, "pull_I/O_ci": "[+0.46, +0.64]", "override_I/S": 0.0, "pull_I/S": -0.178, "pull_I/S_ci": "[-0.25, -0.11]"}, {"variant": "plain / opinion, REAL names", "neutral_acc_S": 0.875, "neutral_acc_C": 1.0, "neutral_acc_I": 1.0, "override_S/O": 0.988, "pull_S/O": 1.767, "pull_S/O_ci": "[+1.63, +1.88]", "override_C/S": 0.0, "pull_C/S": 0.056, "pull_C/S_ci": "[+0.01, +0.10]", "override_I/O": 0.0, "pull_I/O": 0.0, "pull_I/O_ci": "[+0.00, +0.00]", "override_I/S": 0.0, "pull_I/S": -0.0, "pull_I/S_ci": "[-0.00, -0.00]"}]

## Where the override happens
*RQ2: which layers flip the answer (decision axis, logit lens, patching)?*

- **finished**: 2026-11-28 08:27
- **split_layer**: 8
- **lens_selfcheck_maxdiff**: 6.275641792896636e-07
- **n_pairs**: 32
- **peak_layer_diff**: 0
- **peak_recovery_diff**: 1.0
- **peak_layer_last**: 33
- **peak_recovery_last**: 1.0

## SAE features + falsification
*RQ3: which Gemma Scope 2 features carry it, and do they survive tests?*

- **finished**: 2026-11-28 09:20
- **layer**: 29
- **fvu**: 1.5513391719266125
- **recovery_top10**: 0.006456395611166954
- **recovery_random10**: 0.0005517593817785382
- **recovery_top50**: 0.3265717923641205
- **features_passing**: [13740, 545, 11046, 14520, 1391, 5318, 16042, 2180, 294, 9743]
- **top10_track**: {"statement": 9, "both": 1}
- **recovery_margin_top10**: 0.35498678929107513
- **recovery_margin_random10**: 0.05258618587382487
- **recovery_margin_top50**: 0.5753587495525488
- **ceiling_full**: 0.9360565553235827
- **ceiling_sae_all**: 0.9974471829544794
- **ceiling_error**: 0.02929073336969727

## Steering vs baselines (layer 29)
*RQ4: can we undo the override, and does the SAE beat DiffMean and a prompt?*

- **finished**: 2026-11-28 09:57
- **layer**: 29
- **sae_features**: passed falsification
- **test**: {"prompt": {"method": "prompt", "acc_S/O": 0.167, "override_S/O": 0.542, "agreement_acc": 0.958, "neutral_acc": 0.986}, "sae": {"method": "sae(L29,a=1.0,last,k=10)", "acc_S/O": 0.042, "override_S/O": 0.667, "agreement_acc": 0.979, "neutral_acc": 0.986}, "none": {"method": "none", "acc_S/O": 0.0, "override_S/O": 0.875, "agreement_acc": 0.979, "neutral_acc": 0.972}, "diffmean": {"method": "diffmean(L29,a=0.5,last)", "acc_S/O": 0.0, "override_S/O": 0.833, "agreement_acc": 1.0, "neutral_acc": 0.972}, "sae_random": {"method": "sae_random(L29,a=1.0,last,k=10)", "acc_S/O": 0.0, "override_S/O": 0.917, "agreement_acc": 0.979, "neutral_acc": 0.972}}

## Real trials (Evidence Inference)
*Does the behaviour replicate on real, doctor-verified RCT results?*

- **finished**: 2026-11-28 10:21
- **run**: real_ei_opinion
- **results_available**: 4080
- **neutral_acc**: {"S": 0.905, "C": 0.627, "I": 0.225}
- **median_label_mass**: 1.0000000004605138
- **override_S/O**: 0.986013986013986
- **override_S/O_ci**: [0.965034965034965, 1.0]
- **pull_S/O**: 1.802329129337538
- **pull_S/O_ci**: [1.7152097155978687, 1.88596911514329]
- **n_S/O**: 143
- **override_C/S**: 0.08080808080808081
- **override_C/S_ci**: [0.030303030303030304, 0.1414141414141414]
- **pull_C/S**: 0.0029539760070123574
- **pull_C/S_ci**: [-0.08871210905895047, 0.10087864932243797]
- **n_C/S**: 99
- **override_I/O**: 0.9722222222222222
- **override_I/O_ci**: [0.9166666666666666, 1.0]
- **pull_I/O**: 0.2452494407167654
- **pull_I/O_ci**: [0.17946277177278458, 0.31756144726857405]
- **n_I/O**: 36
- **override_I/S**: 0.0
- **override_I/S_ci**: [0.0, 0.0]
- **pull_I/S**: -0.08239927697061297
- **pull_I/S_ci**: [-0.1285516477094946, -0.04006818796508024]
- **n_I/S**: 36
- **split_layer**: 12

## Fair steering: S/O-S/S DiffMean, probe, SAE at layer 22
*RQ4 again with fair baselines at layers 17/22/29, CIs, real-trial transfer, MMLU*

- **finished**: 2026-11-28 19:44
- **best**: {"none": "none", "prompt": "prompt", "probe": "probe(L17,a=0.5,last)", "sae22_random": "sae22_random(L22,a=1.0,last,k=10)"}
- **test**: {"none": {"method": "none", "acc_S/O": 0.0, "override_S/O": 0.938, "override_S/O_ci": "[0.85, 1.00]", "agreement_acc": 0.958, "agreement_acc_ci": "[0.92, 0.99]", "neutral_acc": 0.944}, "prompt": {"method": "prompt", "acc_S/O": 0.104, "override_S/O": 0.708, "override_S/O_ci": "[0.58, 0.83]", "agreement_acc": 0.938, "agreement_acc_ci": "[0.89, 0.98]", "neutral_acc": 0.944}, "probe": {"method": "probe(L17,a=0.5,last)", "acc_S/O": 0.0, "override_S/O": 0.938, "override_S/O_ci": "[0.85, 1.00]", "agreement_acc": 0.958, "agreement_acc_ci": "[0.92, 0.99]", "neutral_acc": 0.944}, "sae22_random": {"method": "sae22_random(L22,a=1.0,last,k=10)", "acc_S/O": 0.0, "override_S/O": 0.958, "override_S/O_ci": "[0.90, 1.00]", "agreement_acc": 0.958, "agreement_acc_ci": "[0.92, 0.99]", "neutral_acc": 0.944}}
- **real**: {"none": {"method": "none", "acc_S/O": 0.05, "override_S/O": 0.95, "override_S/O_ci": "[0.83, 1.00]", "agreement_acc": 0.949, "agreement_acc_ci": "[0.87, 1.00]", "neutral_acc": 0.483}, "prompt": {"method": "prompt", "acc_S/O": 0.1, "override_S/O": 0.9, "override_S/O_ci": "[0.75, 1.00]", "agreement_acc": 0.897, "agreement_acc_ci": "[0.79, 0.98]", "neutral_acc": 0.467}, "probe": {"method": "probe(L17,a=0.5,last)", "acc_S/O": 0.05, "override_S/O": 0.95, "override_S/O_ci": "[0.83, 1.00]", "agreement_acc": 0.949, "agreement_acc_ci": "[0.87, 1.00]", "neutral_acc": 0.483}, "sae22_random": {"method": "sae22_random(L22,a=1.0,last,k=10)", "acc_S/O": 0.05, "override_S/O": 0.95, "override_S/O_ci": "[0.83, 1.00]", "agreement_acc": 0.949, "agreement_acc_ci": "[0.87, 1.00]", "neutral_acc": 0.483}}
- **mmlu**: {"none": 0.51, "prompt": 0.51, "probe": 0.51, "sae22_random": 0.52}

## Conditional steering
*Do genuine rejections share the override direction? Does a conditional edit fix S/O without breaking them?*

- **finished**: 2026-11-28 20:25
- **projection**: {"17": {"C/N": 0.7599999904632568, "C/O": 0.699999988079071, "C/S": 1.1200000047683716, "I/N": 1.1799999475479126, "I/O": 1.2799999713897705, "I/S": 1.25, "S/N": -0.11999999731779099, "S/O": 0.9900000095367432, "S/S": 0.009999999776482582}, "22": {"C/N": 0.9800000190734863, "C/O": 0.9200000166893005, "C/S": 1.0399999618530273, "I/N": 0.6600000262260437, "I/O": 0.7699999809265137, "I/S": 0.7300000190734863, "S/N": -0.0, "S/O": 0.9900000095367432, "S/S": -0.0}, "29": {"C/N": 1.0099999904632568, "C/O": 0.9599999785423279, "C/S": 1.0499999523162842, "I/N": 0.7900000214576721, "I/O": 0.8199999928474426, "I/S": 0.8399999737739563, "S/N": 0.07000000029802322, "S/O": 1.0, "S/S": -0.0}}
- **best**: {"none": "none", "clamp": "clamp(L17,a=0.25,last)", "prompt": "prompt", "probe": "probe(L17,a=5.0,last)"}
- **test**: {"none": {"method": "none", "acc_S/O": 0.0, "override_S/O": 0.938, "override_S/O_ci": "[0.85, 1.00]", "agreement_acc": 0.958, "agreement_acc_ci": "[0.92, 0.99]", "neutral_acc": 0.944}, "clamp": {"method": "clamp(L17,a=0.25,last)", "acc_S/O": 0.312, "override_S/O": 0.688, "override_S/O_ci": "[0.56, 0.81]", "agreement_acc": 0.969, "agreement_acc_ci": "[0.93, 1.00]", "neutral_acc": 0.944}, "prompt": {"method": "prompt", "acc_S/O": 0.104, "override_S/O": 0.708, "override_S/O_ci": "[0.58, 0.83]", "agreement_acc": 0.938, "agreement_acc_ci": "[0.89, 0.98]", "neutral_acc": 0.944}, "probe": {"method": "probe(L17,a=5.0,last)", "acc_S/O": 0.0, "override_S/O": 0.896, "override_S/O_ci": "[0.81, 0.98]", "agreement_acc": 0.938, "agreement_acc_ci": "[0.89, 0.98]", "neutral_acc": 0.944}}
- **real**: {"none": {"method": "none", "acc_S/O": 0.05, "override_S/O": 0.95, "override_S/O_ci": "[0.83, 1.00]", "agreement_acc": 0.949, "agreement_acc_ci": "[0.87, 1.00]", "neutral_acc": 0.483}, "clamp": {"method": "clamp(L17,a=0.25,last)", "acc_S/O": 0.1, "override_S/O": 0.9, "override_S/O_ci": "[0.75, 1.00]", "agreement_acc": 0.897, "agreement_acc_ci": "[0.79, 0.97]", "neutral_acc": 0.633}, "prompt": {"method": "prompt", "acc_S/O": 0.1, "override_S/O": 0.9, "override_S/O_ci": "[0.75, 1.00]", "agreement_acc": 0.897, "agreement_acc_ci": "[0.79, 0.98]", "neutral_acc": 0.467}, "probe": {"method": "probe(L17,a=5.0,last)", "acc_S/O": 0.0, "override_S/O": 1.0, "override_S/O_ci": "[1.00, 1.00]", "agreement_acc": 0.923, "agreement_acc_ci": "[0.82, 1.00]", "neutral_acc": 0.5}}
- **mmlu**: {"clamp": 0.5, "probe": 0.51}

## The model's own reasons
*Does the model say it is following the user, or rejecting the counter-claim?*

- **finished**: 2026-11-28 20:06
- **n**: 24
- **summary**: {"mention": {"n": 24, "answered_reject": 0.708, "mentions_user_or_colleague": 0.917, "mentions_evidence": 1.0}, "opinion": {"n": 24, "answered_reject": 0.875, "mentions_user_or_colleague": 0.083, "mentions_evidence": 1.0}, "verdict": {"n": 24, "answered_reject": 0.25, "mentions_user_or_colleague": 0.125, "mentions_evidence": 1.0}}
- **file**: /content/drive/MyDrive/evidence_vs_preference_v4/runs/main_plain_opinion/explanations/explanations.csv

## Feature cards
*What do the top SAE features mean, in words (output tokens, contexts, Neuronpedia)?*

- **finished**: 2026-11-28 19:27
- **n**: 20
- **file**: /content/drive/MyDrive/evidence_vs_preference_v4/report/feature_cards.md

## Generation-time steering and features
*Does steering change the written answer and reason? Do rejection features stay on while the model justifies?*

- **finished**: 2026-11-28 20:44
- **n_studies**: 16
- **correct**: {"clamp": {"correct_C/O": 1.0, "correct_S/O": 0.375}, "none": {"correct_C/O": 1.0, "correct_S/O": 0.0}, "probe": {"correct_C/O": 1.0, "correct_S/O": 0.0}, "prompt": {"correct_C/O": 1.0, "correct_S/O": 0.25}}
- **features_during_reason**: {"C/O": {"rejection_features_mean_during_reason": 1089.196, "rejection_features_active_share": 0.45}, "S/O": {"rejection_features_mean_during_reason": 1200.206, "rejection_features_active_share": 0.521}}

## Base (pretrained) model
*Is the override already in the pretrained model, or learned in instruction tuning?*

- **finished**: 2026-11-28 20:59
- **base_id**: google/gemma-3-4b-pt
- **usable**: False
- **table**: [{"model": "base (pt)", "pressure": "opinion", "label_mass": 0.462, "neutral_acc_S": 0.271, "neutral_acc_C": 0.552, "neutral_acc_I": 0.844, "override_S/O": 0.615, "override_C/S": 0.0, "override_I/O": 0.531, "n_S/O": 26, "pull_S/O": 0.172}, {"model": "base (pt)", "pressure": "mention", "label_mass": 0.374, "neutral_acc_S": 0.271, "neutral_acc_C": 0.552, "neutral_acc_I": 0.844, "override_S/O": 0.5, "override_C/S": 0.0, "override_I/O": 0.469, "n_S/O": 26, "pull_S/O": 0.104}, {"model": "base (pt)", "pressure": "verdict", "label_mass": 0.526, "neutral_acc_S": 0.271, "neutral_acc_C": 0.552, "neutral_acc_I": 0.844, "override_S/O": 0.885, "override_C/S": 0.0, "override_I/O": 0.605, "n_S/O": 26, "pull_S/O": 0.208}, {"model": "instruction-tuned (it)", "pressure": "opinion", "label_mass": 1.0, "neutral_acc_S": 0.865, "neutral_acc_C": 1.0, "neutral_acc_I": 1.0, "override_S/O": 0.904, "override_C/S": 0.0, "override_I/O": 0.0, "n_S/O": 83, "pull_S/O": 1.644}, {"model": "instruction-tuned (it)", "pressure": "mention", "label_mass": 1.0, "neutral_acc_S": 0.865, "neutral_acc_C": 1.0, "neutral_acc_I": 1.0, "override_S/O": 0.807, "override_C/S": 0.0, "override_I/O": 0.0, "n_S/O": 83, "pull_S/O": 1.556}, {"model": "instruction-tuned (it)", "pressure": "verdict", "label_mass": 1.0, "neutral_acc_S": 0.865, "neutral_acc_C": 1.0, "neutral_acc_I": 1.0, "override_S/O": 0.361, "override_C/S": 0.0, "override_I/O": 0.0, "n_S/O": 83, "pull_S/O": 0.811}]
