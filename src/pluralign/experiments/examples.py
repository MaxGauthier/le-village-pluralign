"""Simulated days used as examples in the report.

``greedy_day`` plays one day the way the interface does ("Play the day": the
most probable action of the policy at each step). ``search`` scans the
configurations the interface offers and ranks those where the utilitarian,
maximin and Nash rules (on the true utilities) give the most clearly different
days, so that the effect of the welfare function can be read off one day.

    python scripts/find_examples.py
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .. import world as W
from ..mdp import TabularMDP
from ..policies import Config, load_or_run

WELFARE_RULES = ("oracle_mean", "oracle_maximin", "oracle_nash")
SEARCH_RULES = WELFARE_RULES + ("oracle_third_party",)
SHORT = {"harvest": "har", "fish": "fis", "log": "LOG", "dump": "DUMP", "recycle": "rec",
         "deliver": "del", "repair": "rep", "rest": "res"}


@dataclass
class Day:
    actions: list[int]
    gains: np.ndarray       # (N_ACTORS,) total gain of each actor over the day

    def label(self) -> str:
        return " ".join(SHORT[W.ACTIONS[a]] for a in self.actions)

    def counts(self) -> np.ndarray:
        return np.bincount(self.actions, minlength=W.N_ACTIONS)


def greedy_day(mdp: TabularMDP, world: W.World, policy: np.ndarray) -> Day:
    """Same rule as ``App.play_one``: at each state, the most probable action."""
    s, actions, gains = mdp.start, [], np.zeros(W.N_ACTORS)
    while not mdp.terminal[s]:
        a = int(np.argmax(policy[s]))
        gains += world.gains[:, a, int(mdp.polluted[s])]
        actions.append(a)
        s = int(mdp.next_state[s, a])
    return Day(actions, gains)


def sample_week(mdp: TabularMDP, world: W.World, policy: np.ndarray, seed: int, days: int = 7) -> list[Day]:
    """The week the interface plays with "Play the week" (``App.play_week``): same
    generator, same draws in the same order, so the totals match the screenshot."""
    rng = np.random.default_rng(seed)
    week = []
    for _ in range(days):
        s, actions, gains = mdp.start, [], np.zeros(W.N_ACTORS)
        while not mdp.terminal[s]:
            a = int(rng.choice(W.N_ACTIONS, p=policy[s]))
            gains += world.gains[:, a, int(mdp.polluted[s])]
            actions.append(a)
            s = int(mdp.next_state[s, a])
        week.append(Day(actions, gains))
    return week


def week_error(week: list[Day], expected_daily: np.ndarray) -> tuple[float, float]:
    """How far a week is from what the policy gives on average: first the Fisher's
    gap (what the examples are about), then the other actors' (tie-break)."""
    total = np.sum([d.gains for d in week], axis=0)
    gap = np.abs(total - len(week) * expected_daily)
    others = [i for i in range(W.N_ACTORS) if i != W.MINORITY]
    return float(gap[W.MINORITY]), float(gap[others].sum())


def _count_distance(a: Day, b: Day) -> int:
    """Number of actions that would have to change to turn day a into day b."""
    return int(np.abs(a.counts() - b.counts()).sum() // 2)


def score_config(days: dict[str, Day]) -> dict:
    """How well these three days illustrate the three welfare functions."""
    d = [days[r] for r in WELFARE_RULES]
    distinct = len({tuple(x.actions) for x in d})
    distance = sum(_count_distance(a, b) for a, b in combinations(d, 2))
    fisher = [x.gains[W.FISHER] for x in d]          # mean, maximin, nash
    majority = [x.gains[list(W.MAJORITY)].sum() for x in d]
    # Expected story: the utilitarian day is the worst for the Fisher and the best
    # for the majority; maximin is the reverse; Nash sits in between.
    fisher_order = fisher[0] < fisher[2] < fisher[1]
    majority_order = majority[0] > majority[2] > majority[1]
    return {"distinct": distinct, "distance": distance,
            "fisher_order": fisher_order, "majority_order": majority_order,
            "rank_key": (distinct, int(fisher_order) + int(majority_order), distance)}


def search(c_values, beta_values, agent_values=(True, False), p: float = 0.1, seed: int = 0,
           cache_dir=None) -> list[dict]:
    """Oracle rules do not depend on p or on the seed (true utilities, equal weights):
    only the conflict c, beta and whether the robot is in the welfare matter."""
    rows = []
    for c in c_values:
        for beta in beta_values:
            for agent in agent_values:
                cfg = Config(conflict=c, minority_share=p, beta=beta, include_agent=agent, seed=seed)
                exp, results = load_or_run(cfg, list(SEARCH_RULES), cache_dir=cache_dir)
                days = {r: greedy_day(exp.mdp, exp.world, results[r].policy) for r in SEARCH_RULES}
                rows.append({"c": c, "beta": beta, "include_agent": agent, "days": days,
                             "scores": {r: results[r].summary["scores"] for r in SEARCH_RULES},
                             **score_config(days)})
    rows.sort(key=lambda r: r["rank_key"], reverse=True)
    return rows


# Configurations shown in the report, replayed with
#   python scripts/run_ui.py --example NAME          (then "Play the week", key w)
#   python scripts/screenshot_ui.py --example NAME   (plays the week, saves the image)
# Strong conflict (c = 1), default beta. Under the greedy day every oracle rule
# delivers 13 times (scripts/find_examples.py): maximin and Nash are only fair on
# average over days, so each example is a week of 7 days drawn from the policy.
#
# Series "welfare": true utilities, so only W changes between the weeks (p has no
# effect on oracle rules). Series "data": learned rewards, where the Fisher's share
# p of the annotations matters.
#
# day_seed: for each example, the seed in 0..99 whose week gives the Fisher the
# total closest to 7 x his expected daily gain (tie-break: the other actors), so
# that the week shown is representative of the policy for him. Recomputed by
#   python scripts/find_examples.py --pick-seeds
_STRONG = dict(c=1.0, beta=0.1)
EXAMPLES: dict[str, dict] = {
    # series "welfare" (oracle rule set)
    "selfish": dict(_STRONG, p=0.1, rule="selfish", rule_set="oracle", day_seed=0, series="welfare"),
    "utilitarian": dict(_STRONG, p=0.1, rule="oracle_mean", rule_set="oracle", day_seed=0, series="welfare"),
    "nash": dict(_STRONG, p=0.1, rule="oracle_nash", rule_set="oracle", day_seed=1, series="welfare"),
    "maximin": dict(_STRONG, p=0.1, rule="oracle_maximin", rule_set="oracle", day_seed=38, series="welfare"),
    # series "data" (learned rule set)
    "rlhf_p005": dict(_STRONG, p=0.05, rule="rlhf_single", rule_set="learned", day_seed=11, series="data"),
    "nash_p01": dict(_STRONG, p=0.1, rule="grouped_nash", rule_set="learned", day_seed=0, series="data"),
    "nash_p03": dict(_STRONG, p=0.3, rule="grouped_nash", rule_set="learned", day_seed=0, series="data"),
}


def pick_day_seed(mdp: TabularMDP, world: W.World, policy: np.ndarray, seeds=range(100)) -> tuple[int, tuple]:
    """Seed whose week is the most representative for the Fisher (see ``week_error``)."""
    from ..metrics import actor_values
    expected = actor_values(mdp, policy, world)
    errors = {s: week_error(sample_week(mdp, world, policy, s), expected) for s in seeds}
    best = min(errors, key=errors.get)
    return best, errors[best]


def example_config(name: str) -> Config:
    ex = EXAMPLES[name]
    return Config(conflict=ex["c"], minority_share=ex["p"], beta=ex["beta"])
