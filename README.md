# svo_adapt — partner type vs partner diversity in two-player Clean Up

Nine partner policies ("personas") span the social value orientation (SVO) spectrum,
θ = 0°, 11.25°, …, 90°, with utility U = r_self·cos θ + r_other·sin θ.
Learners maximise the collective return and differ only in their training partner:

| condition | training partner |
|---|---|
| `random` | sampled from all nine personas every episode |
| `fixed0` | always the 0° (individualistic) persona |
| `fixed45` | always the 45° (cooperative) persona |
| `fixed90` | always the 90° (altruistic) persona |

All learners are evaluated zero-shot against a held-out persona population.
Environment: Melting Pot 2.0 `clean_up`, restricted to two players (1v1), 1,000-step episodes.

## Main results

Zero-shot collective return per episode, mean over the nine held-out partners
(`results/analysis/variability.csv`, per-partner values in `results/analysis/per_partner_returns.csv`):

| condition | mean | CV across partners | learner seeds |
|---|---|---|---|
| fixed90 | 625 | 0.47 | 1 |
| random | 413 | 0.55 | 3 |
| fixed45 | 232 | 0.60 | 3 |
| fixed0 | 177 | 0.72 | 1 |

- `fixed90` is highest with every held-out partner; `random` beats `fixed45` for partners ≥ 33.75°.
- The training partner decides who eats: `random`/`fixed90` learners harvest themselves, `fixed0`/`fixed45` learners leave the apples to the partner.
- Learner cleaning is explained mostly by river pollution, little by partner angle (R² 0.25 → 0.27 for `fixed90`), and perturbing the global pollution/apple input changes the return by 4–16%.

## Layout
```
common/            environment wrapper (2-player Clean Up), SVO utility, networks, PPO, evaluation rollouts
train_personas.py  train the nine personas jointly as one population
select_stuck.py    flag personas far off the θ trend (re-initialised from the lower-θ neighbour)
validate_personas.py  persona check: Spearman(θ, clean share) ≥ 0.9 and Spearman(θ, eat ratio) ≤ −0.9
train_learner.py   learner training (--partner-mode random | fixed --fixed-theta k)
eval_zeroshot.py   zero-shot evaluation vs held-out personas (--g-mode shuffle|const: global-input ablation)
analyze.py         return decomposition, across-partner variability, state-vs-partner analysis, ablation table
make_figures.py    report figures 1–2
tests/             CPU unit tests
results/
  personas/        validation of each persona population (population1_failed did not pass the check)
  zeroshot/        per-episode zero-shot results, one folder per condition (all seeds)
  global_input_ablation/  zero-shot results with the learner's pollution/apple input shuffled or constant
  analysis/        tables produced by analyze.py
  figures/         figures produced by make_figures.py
```
Checkpoints and per-step evaluation records (`rec_*.npz`, ≈2.5 GB) are not included.

## Reproduce
Conda env with `meltingpot` installed; run every command from this folder. Persona index k = θ / 11.25°.

```bash
# 1. personas (per population p = 0, 1, 2; 23M steps)
python train_personas.py --out runs/population$p/stage1 --seed $p --num-envs 18 --total-steps 5000000 \
    --svo-mode utility --gamma 0.995 --curriculum --curr-end-frac 0.5 --clean-bonus 0.05 --bonus-end-frac 0.5
python train_personas.py --out runs/population$p/stage2 --seed $p --num-envs 18 --total-steps 10000000 \
    --svo-mode utility --gamma 0.995 --init runs/population$p/stage1/personas_final.pt --ent-start 0.01 --ent-end 0.005
COPY=$(python select_stuck.py runs/population$p/stage2/train_log.csv)
python train_personas.py --out runs/population$p/stage3 --seed $p --num-envs 18 --total-steps 8000000 \
    --svo-mode utility --gamma 0.995 --init runs/population$p/stage2/personas_final.pt --copy-from "$COPY" \
    --ent-start 0.01 --ent-end 0.005

# 2. persona check (population 0 = training partners, population 2 = held-out partners)
python validate_personas.py --personas runs/population2/personas_final.pt --reference runs/population0/personas_final.pt \
    --episodes 4 --out results/personas/population2_vs_population0

# 3. learners (10M steps each)
python train_learner.py --out runs/random_s$s  --partners runs/population0/personas_final.pt --partner-mode random --seed $s --total-steps 10000000
python train_learner.py --out runs/fixed90_s$s --partners runs/population0/personas_final.pt --partner-mode fixed --fixed-theta 8 --seed $s --total-steps 10000000
#   fixed45: --fixed-theta 4, fixed0: --fixed-theta 0

# 4. zero-shot evaluation (+ global-input ablation)
python eval_zeroshot.py --learners runs/random_s*/learner_final.pt --partners runs/population2/personas_final.pt \
    --episodes 20 --out results/zeroshot/random
python eval_zeroshot.py --g-mode shuffle --learners runs/{random,fixed45,fixed90}_s0/learner_final.pt \
    --partners runs/population2/personas_final.pt --episodes 10 --out results/global_input_ablation/shuffle

# 5. tables and figures
python analyze.py && python make_figures.py
```
`personas_final.pt` of each population is the stage-3 output. Each run used one GPU and 12 CPU cores
(about 11 h per persona population, 4.6 h per learner).
