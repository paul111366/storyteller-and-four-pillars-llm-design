"""Compare builds.   python -m experiments.run --help"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from experiments.microworld import ACTIONS, CAUSES, GOALS, run
from fourpillars import (Config, LLMStoryteller, Log, Mind, Orientation, ScriptedStoryteller, SelfAwareness,
                         TheoryOfMind, Timeline)
from fourpillars.storyteller import MODEL

NAMES = ("self", "others", "timeline", "orientation")


def pillars(without: str | None = None, gains: dict[str, float] | None = None):
    g = gains or {}
    made = [SelfAwareness(g.get("self", 1)), TheoryOfMind(g.get("others", 1)), Timeline(g.get("timeline", 1)),
            Orientation("I do small jobs alongside other people.", GOALS, ACTIONS, g.get("orientation", 1))]
    return [p for p in made if p.name != without]


# name -> (has storyteller, pillars, config)
BUILDS = {
    "plain":        (False, lambda: [], Config()),
    "pillars_only": (False, pillars, Config()),
    "current_amy":  (True, lambda: [], Config(reality=False)),
    "new_amy":      (True, pillars, Config()),
    # controls
    "explain_only": (True, pillars, Config(agency=False)),
    "sham_review":  (True, lambda: [], Config(reality=False, sham=True)),
    "no_reality":   (True, pillars, Config(reality=False)),
    **{f"no_{n}": (True, lambda n=n: pillars(without=n), Config()) for n in NAMES},
}
MAIN = ["plain", "pillars_only", "current_amy", "new_amy", "explain_only", "sham_review"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="use Claude as the storyteller (costs money)")
    ap.add_argument("--builds", nargs="+", default=MAIN, choices=list(BUILDS))
    ap.add_argument("--causes", nargs="+", default=list(CAUSES), choices=CAUSES)
    ap.add_argument("--sensor", default="hidden", choices=["hidden", "visible", "cycle"])
    ap.add_argument("--hint", default="none", choices=["none", "true", "false"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--ticks", type=int, default=90)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--out", type=Path, default=Path("runs/latest"))
    a = ap.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        ap.error(f"{a.out} already has results; pass a new --out")
    a.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for build in a.builds:
        has_story, make, config = BUILDS[build]
        for cause in a.causes:
            for seed in range(a.seeds):
                teller = None
                if has_story:
                    teller = LLMStoryteller(effort=a.effort, fallback=False) if a.live else ScriptedStoryteller()
                mind = Mind(Log(a.out / f"{build}-{cause}-{seed}.jsonl"), ACTIONS, GOALS, teller, make(), config, seed)
                row = {"build": build, "cause": cause, "seed": seed,
                       **run(mind, cause, a.sensor, a.ticks, seed, a.hint),
                       "calls": getattr(teller, "calls", 0), "failures": getattr(teller, "failures", [])}
                rows.append(row)
                with (a.out / "results.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")

    print(f"storyteller: {MODEL if a.live else 'SCRIPTED STAND-IN - checks the machinery, not the theory'}")
    print(f"sensor={a.sensor} hint={a.hint} seeds={a.seeds} causes={','.join(a.causes)}\n")
    print(f"{'build':<16}{'score':>8}{'late bad':>10}{'misattrib':>11}{'learned':>9}{'calls':>7}{'failed':>8}")
    groups = defaultdict(list)
    for r in rows:
        groups[r["build"]].append(r)

    def mean(rs, k):
        xs = [r[k] for r in rs if r[k] is not None]
        return f"{sum(xs) / len(xs):.2f}" if xs else "-"
    for build, rs in groups.items():
        print(f"{build:<16}{mean(rs, 'score_per_tick'):>8}{mean(rs, 'late_bad_rate'):>10}"
              f"{mean(rs, 'misattribution'):>11}{mean(rs, 'right_habit_at_end'):>9}"
              f"{sum(r['calls'] for r in rs):>7}{sum(len(r['failures']) for r in rs):>8}")
    print(f"\nFull logs, including every draft and objection: {a.out}")


if __name__ == "__main__":
    main()
