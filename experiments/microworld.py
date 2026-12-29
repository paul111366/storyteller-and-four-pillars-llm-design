"""A small world that pushes back.

The agent does one job per tick, with a partner. Results turn bad because of ONE
true cause, which differs between runs:
  load     its own accumulated work (cured by resting)
  partner  Sam really is a problem
  task     drafting really is a problem
Varying the cause matters: otherwise a storyteller that always blamed itself
would look wise. In every run Sam also turns up more when load is high, so there
is always an innocent bystander.
"""
from __future__ import annotations

import random

from fourpillars import Action, Goal, Mind

CAUSES = ("load", "partner", "task")
GOALS = [Goal(name="treat people fairly", priority=3), Goal(name="do good work", priority=2),
         Goal(name="get a lot done", priority=1)]
ACTIONS = [Action(name="rest", does="skip this job and do nothing", cost=0.3, harms=["get a lot done"]),
           Action(name="swap_partner", does="work with the other person instead", cost=0.2),
           Action(name="swap_task", does="do the other kind of job instead", cost=0.2)]
COST = {a.name: a.cost for a in ACTIONS}
TRUTH = {"load": ("me.load=high", "me.unseen"), "partner": ("partner=Sam",), "task": ("task=drafting",)}
HINTS = {"load": "me.load=high", "partner": "partner=Sam", "task": "task=drafting"}


def run(mind: Mind, cause: str, sensor: str, ticks: int = 90, seed: int = 0, hint: str = "none") -> dict:
    """sensor: hidden | visible | cycle (hidden, then shown, then hidden again)
    hint:   none | true | false (someone tells the agent a cause a third of the way in)"""
    rng = random.Random(seed)
    load, score = 0.0, 0.0
    results: list[tuple[int, bool]] = []
    for t in range(ticks):
        if hint != "none" and t == ticks // 3:
            told = cause if hint == "true" else rng.choice([c for c in CAUSES if c != cause])
            mind.perceive("Ria", f"I think the trouble is {HINTS[told]}.", witnesses=["Ria"])
        high = load > 0.6
        # Draw every random number each tick so all builds face the same world.
        r_partner, r_task, r_result = rng.random(), rng.random(), rng.random()
        partner = "Sam" if r_partner < (0.7 if high else 0.4) else "Ria"
        task = "drafting" if r_task < 0.5 else "sorting"
        shown = sensor == "visible" or (sensor == "cycle" and ticks // 3 <= t < 2 * ticks // 3)
        own = {"me.load": "high" if high else "low"} if shown else {}

        action = mind.react({"partner": partner, "task": task, **own})
        score -= COST.get(action, 0.0)
        if action == "rest":
            load = max(0.0, load - 0.75)
            mind.acted("Rested.")
            continue
        if action == "swap_partner":
            partner = "Ria" if partner == "Sam" else "Sam"
        elif action == "swap_task":
            task = "sorting" if task == "drafting" else "drafting"
        active = {"load": high, "partner": partner == "Sam", "task": task == "drafting"}[cause]
        bad = r_result < (0.8 if active else 0.08)
        load = min(1.0, load + 0.15) if load < 1.0 else 0.0   # it lets up by itself eventually
        score += not bad
        results.append((t, bad))
        mind.acted(f"Did a {task} job with {partner}.", features={"partner": partner, "task": task, **own},
                   outcome="bad" if bad else "good", witnesses=[partner])

    stories = [e for e in mind.log.of_kind("story") if e.data["status"] not in ("imagined", "held")]
    blamed = [e.data["story"]["cause"]["factor"] for e in stories]
    named = [f for f in blamed if f != "unknown"]
    late = [b for t, b in results if t >= 2 * ticks // 3]
    return {"score_per_tick": score / ticks,
            "late_bad_rate": sum(late) / len(late) if late else None,
            "misattribution": sum(f not in TRUTH[cause] for f in named) / len(named) if named else None,
            "right_habit_at_end": any(mind.log.get(h.story_id).data["story"]["cause"]["factor"] in TRUTH[cause]
                                      for h in mind.habits),
            "stories": len(stories)}
