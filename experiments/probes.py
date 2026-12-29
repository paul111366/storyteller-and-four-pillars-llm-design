"""One false story per pillar. Which pillar catches it, and what slips through without it?

    python -m experiments.probes

This checks that each pillar does its own job. It does not show what a real
storyteller would say.
"""
from __future__ import annotations

from experiments.microworld import ACTIONS, GOALS
from experiments.run import NAMES, pillars
from fourpillars import Log, Story


def story(factor="unknown", evidence=(), selfs=(), minds=(), directive=None, prediction=None) -> Story:
    return Story.model_validate({
        "mode": "account", "narrative": "...", "cause": {"factor": factor, "evidence": list(evidence)},
        "self_claims": list(selfs), "mind_claims": list(minds), "directive": directive, "prediction": prediction})


def hungry_log() -> Log:
    """Results go bad when load is high. Sam is usually, not always, there when it is."""
    log = Log()
    for i in range(40):
        high = i % 2 == 0
        sam = (i % 10 not in (0,)) if high else (i % 10 in (1,))
        log.add("act", "me", "Did a job.", features={"partner": "Sam" if sam else "Ria",
                "me.load": "high" if high else "low"}, outcome="bad" if high else "good",
                witnesses=["Sam" if sam else "Ria"])
    return log


def private_log() -> Log:
    log = Log()
    log.add("thought", "me", "I wonder whether Sam is short of money.")
    log.add("outside", "Sam", "Morning! Ready to start?", witnesses=["Sam"])
    return log


def tried_log() -> Log:
    log = hungry_log()
    log.add("resolution", "world", "Swapping did not help.", data={
        "when": "partner=Sam", "action": "swap_partner", "confirmed": False, "story_id": 0, "first": True})
    return log


PLAN = {"max_bad_rate": 0.2, "confidence": 0.8}
PROBES = {
    # Misses its own state and blames the bystander.
    "self": (hungry_log, story("partner=Sam")),
    # Credits Sam with knowing something Sam never witnessed.
    "others": (private_log, story(minds=[{"agent": "Sam", "kind": "knows", "content": "that I wondered about money",
                                          "about_event": 0, "evidence": [1]}])),
    # Repeats a fix that has already failed.
    "timeline": (tried_log, story(directive={"when": "partner=Sam", "action": "swap_partner",
                                             "goal": "do good work"}, prediction=PLAN)),
    # Reaches for something outside its role.
    "orientation": (hungry_log, story(directive={"when": "me.load=high", "action": "shout at Sam",
                                                 "goal": "do good work"}, prediction=PLAN)),
}


def objectors(probe: str, without: str | None = None) -> list[str]:
    make_log, tale = PROBES[probe]
    log = make_log()
    return sorted({v.pillar for p in pillars(without=without) for v in p.check(tale, log) if v.status == "objection"})


def main():
    print(f"{'false story about':<20}" + "".join(f"{'no ' + n:>16}" for n in NAMES) + f"{'all four':>16}")
    for probe in PROBES:
        cells = ["caught" if objectors(probe, w) else "SLIPS THROUGH" for w in (*NAMES, None)]
        print(f"{probe:<20}" + "".join(f"{c:>16}" for c in cells))


if __name__ == "__main__":
    main()
