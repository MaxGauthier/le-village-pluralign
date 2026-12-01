# The Village (`pluralign`)

A small testbed for **pluralistic alignment** with simulated preference feedback (IFT6162 project, Université de Montréal).

A robot plans its day in a village by choosing among eight macro-actions: harvest, fish, log, dump, recycle, deliver, repair and rest. Each choice helps or hurts the other actors: the Farmer, the Fisher, the Merchant, the Residents and Nature. Dumping waste in the lake pays off for the majority, but it pollutes the lake for the rest of the day, and the Fisher, a minority among the villagers, bears the cost. The robot learns its reward from the villagers' pairwise preferences over days.

The question is **which reward rule keeps the minority from being erased** as the minority share `p` and the level of conflict `c` between actors vary.

## Pipeline

| Step | Module | What it does |
|---|---|---|
| World and MDP | `world.py`, `mdp.py` | Finite-horizon tabular MDP over (location, time left, lake clean/polluted), with one reward table per actor |
| Simulated annotators | `annotators.py` | Annotators from hidden groups compare pairs of days under a Bradley–Terry model |
| Reward learning | `reward_learning.py` | Single pooled model (standard RLHF), EM mixture without group labels (MaxMin-RLHF), or one model per known group |
| Aggregation | `aggregation.py`, `solver.py` | KL-regularised soft value iteration under utilitarian, egalitarian (soft-min), Nash, or damage-constrained welfare |
| Evaluation | `metrics.py` | Per-actor normalised scores, Gini, damage to Nature, minority erasure |

The rules compared are listed in `policies.py`. They include oracle versions that use the true utilities, as upper bounds.

## Install

Requires Python ≥ 3.11.

```bash
pip install -e .
```

## Usage

Interactive village (pygame): play the robot's day by hand or let it follow a rule, and watch each actor's score.

```bash
python -c "from pluralign.ui.app import main; main()"
```

Keys: `1`–`8` take an action, `space` runs one agent step, `return` plays the day, `w` plays the week, `n` starts a new day.

Experiments:

```bash
# Borda-count sanity check on a 3-arm bandit (Siththaranjan et al., ICLR 2024)
python -m pluralign.experiments.bandit

# Sweep over p, c and seeds for every rule -> results/sweep.csv
python -c "from pluralign.experiments.sweep import main_sweep; main_sweep()"

# Figures from the results
python -c "from pluralign.experiments.figures import make_all; make_all()"
```

## Credits

The map tiles come from the CC0 *16x16 Puny World* tileset by Shade (OpenGameArt).
