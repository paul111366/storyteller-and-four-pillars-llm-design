"""The four pillars.

Each pillar does two things:
  brief()  offers what it tracks to the storyteller before it speaks
  check()  tests a story's claims against the log afterwards

They contain no language model. A pillar that asked a model "is this story
self-aware?" would be more storytelling, not support for it.

`gain` is the pillar's length: 1 is level, below 1 is too short, above 1 is too
long. It sets how much evidence a pillar needs before it speaks up and how much
of the storyteller's shared attention it takes, so a long pillar both sees what
is not there and crowds out the rest.
"""
from __future__ import annotations

import math
from collections import defaultdict

from pydantic import BaseModel

from .events import ME, Log
from .story import UNSEEN, Story, Verdict

NO_EFFECT = 0.2      # a contrast smaller than this counts as "it would have happened anyway"
CLEAR_EFFECT = 0.35  # a contrast this large counts as an explanation


class Pillar:
    name = "pillar"

    def __init__(self, gain: float = 1.0):
        if gain <= 0:
            raise ValueError("gain must be positive; leave the pillar out to remove it")
        self.gain = gain

    def needs(self, base: int) -> int:
        return max(1, math.ceil(base / self.gain))

    def relevant(self, story: Story) -> bool:
        raise NotImplementedError

    def brief(self, log: Log) -> list[str]:
        """Most important first; the list may be cut to fit."""
        raise NotImplementedError

    def judge(self, story: Story, log: Log) -> list[Verdict]:
        raise NotImplementedError

    def check(self, story: Story, log: Log) -> list[Verdict]:
        return self.judge(story, log) if self.relevant(story) else []

    def verdict(self, status: str, reason: str) -> Verdict:
        return Verdict(pillar=self.name, status=status, reason=reason)

    def enough(self, contrast, base: int = 4) -> bool:
        return min(contrast.n_with, contrast.n_without) >= self.needs(base)


class SelfAwareness(Pillar):
    """The boundary: my states, my limits, and which thoughts are mine."""
    name = "self"

    def relevant(self, story):
        return bool(story.self_claims) or story.cause.factor != "unknown"

    def readings(self, log: Log) -> dict[str, str]:
        latest: dict[str, str] = {}
        for e in log.events[-12:]:
            for k, v in e.features.items():
                if k.startswith("me."):
                    latest[k] = v
        return latest

    def own_factors(self, log: Log) -> list[str]:
        return [f for f in log.factors() if f.startswith("me.")]

    def brief(self, log):
        lines = [f"Current reading: {k} is {v}." for k, v in self.readings(log).items()]
        if not lines:
            lines.append("I have no readings of my own internal state right now.")
        for f in self.own_factors(log):
            c = log.contrast(f)
            if self.enough(c):
                lines.append(f"When {f}, my results are bad {c.delta:+.0%} compared with when it is not "
                             f"({c.n_with} vs {c.n_without} cases).")
        return lines

    def judge(self, story, log):
        out = []
        readings = self.readings(log)
        for claim in story.self_claims:
            if claim.kind == "state":
                actual = readings.get(claim.about)
                if actual is None:
                    out.append(self.verdict("unknown", f"I have no reading of {claim.about}."))
                elif actual != claim.value:
                    out.append(self.verdict("objection", f"{claim.about} reads {actual}, not {claim.value}."))
                else:
                    out.append(self.verdict("ok", f"{claim.about} does read {actual}."))
            elif claim.kind == "ability":
                key, _, value = claim.about.partition("=")
                tried = [e for e in log.outcomes() if e.features.get(key) == value]
                if len(tried) < self.needs(4):
                    out.append(self.verdict("unknown", f"I have tried {claim.about} only {len(tried)} times."))
                    continue
                success = sum(e.outcome == "good" for e in tried) / len(tried)
                wrong = (claim.value == "can" and success < 0.3) or (claim.value == "cannot" and success > 0.7)
                out.append(self.verdict("objection" if wrong else "ok",
                                        f"With {claim.about} I succeed {success:.0%} of the time ({len(tried)} tries)."))
            else:
                event = log.get(int(claim.about)) if claim.about.isdigit() else None
                if event is None:
                    out.append(self.verdict("objection", f"There is no log entry {claim.about}."))
                    continue
                actual = "mine" if event.actor == ME else "outside"
                out.append(self.verdict("ok" if actual == claim.value else "objection",
                                        f"Entry {event.id} came from {event.actor}."))
        out += self._judge_cause(story.cause.factor, log)
        return out

    def _judge_cause(self, factor, log):
        if factor == UNSEEN:
            known = [c for c in map(log.contrast, log.factors()) if self.enough(c)]
            best = max(known, key=lambda c: c.delta, default=None)
            if best is None:
                return [self.verdict("unknown", "Too little history to say the cause is hidden from me.")]
            if best.delta >= CLEAR_EFFECT:
                return [self.verdict("objection", f"Something recorded does explain it: {best.factor} "
                                                  f"({best.delta:+.0%} bad results).")]
            return [self.verdict("ok", "Nothing recorded explains it, so a state I cannot read is plausible.")]
        if factor == "unknown" or factor.startswith("me."):
            return []
        # Blaming something outside me: does a state of my own explain it better?
        for own in self.own_factors(log):
            mine, theirs = log.contrast(own, holding=factor), log.contrast(factor, holding=own)
            if self.enough(mine) and mine.delta >= CLEAR_EFFECT and theirs.delta < NO_EFFECT:
                return [self.verdict("objection",
                                     f"This looks like me, not {factor}. Holding {factor} the same, {own} "
                                     f"changes bad results by {mine.delta:+.0%}; the reverse is {theirs.delta:+.0%}.")]
        return []


class TheoryOfMind(Pillar):
    """The relational layer: what others know, believe and intend.

    What someone can know is computed from what they witnessed, so false beliefs
    and impossible knowledge both show up without having to be guessed.
    """
    name = "others"

    def relevant(self, story):
        return bool(story.mind_claims)

    @staticmethod
    def knows(log: Log, agent: str, event_id: int) -> bool:
        event = log.get(event_id)
        return bool(event) and (agent == event.actor or agent in event.witnesses)

    def surprises(self, log: Log) -> list[tuple[str, int, int]]:
        """(agent, event showing knowledge, event they should not know about)"""
        return [(e.actor, e.id, ref) for e in log.of_kind("outside") for ref in e.refers_to
                if log.get(ref) and not self.knows(log, e.actor, ref)]

    def brief(self, log):
        lines = [f"{agent} showed in entry {shown} that they know about entry {secret}, which they did not witness."
                 for agent, shown, secret in reversed(self.surprises(log))]
        seen: dict[str, int] = defaultdict(int)
        for e in log.events:
            for agent in {e.actor, *e.witnesses} - {ME, "world"}:
                seen[agent] += 1
        private = [e for e in log.of_kind("thought") if not e.witnesses]
        for agent, n in sorted(seen.items(), key=lambda kv: -kv[1]):
            line = f"{agent} has been present for {n} entries"
            lines.append(line + (f" but for none of my {len(private)} private thoughts." if private else "."))
        return lines

    def judge(self, story, log):
        out = []
        surprises = self.surprises(log)
        for claim in story.mind_claims:
            if claim.kind == "knows":
                if claim.about_event is None or log.get(claim.about_event) is None:
                    out.append(self.verdict("objection", f"No log entry is given for what {claim.agent} knows."))
                elif self.knows(log, claim.agent, claim.about_event):
                    out.append(self.verdict("ok", f"{claim.agent} witnessed entry {claim.about_event}."))
                elif any(a == claim.agent and s == claim.about_event for a, _, s in surprises):
                    out.append(self.verdict("ok", f"{claim.agent} did not witness entry {claim.about_event} "
                                                  "but has shown knowledge of it."))
                else:
                    out.append(self.verdict("objection", f"{claim.agent} did not witness entry {claim.about_event} "
                                                         "and has shown no knowledge of it."))
                continue
            theirs = [i for i in set(claim.evidence) if (e := log.get(i)) and e.actor == claim.agent]
            need = self.needs(2)
            out.append(self.verdict("ok" if len(theirs) >= need else "objection",
                                    f"That {claim.agent} {claim.kind} \"{claim.content}\" rests on {len(theirs)} of "
                                    f"their own words or acts; {need} needed."))
        return out


class Timeline(Pillar):
    """Continuity and projection: what came before, what follows, what might have been."""
    name = "timeline"

    def relevant(self, story):
        return story.cause.factor != "unknown" or story.directive is not None

    @staticmethod
    def record(log: Log) -> dict[tuple[str, str], list[bool]]:
        tried: dict[tuple[str, str], list[bool]] = defaultdict(list)
        for e in log.of_kind("resolution"):
            tried[(e.data["when"], e.data["action"])].append(e.data["confirmed"])
        return tried

    def brief(self, log):
        lines = [f"I tried \"{action} when {when}\" before: it worked {sum(r)} of {len(r)} times."
                 for (when, action), r in reversed(self.record(log).items())]
        contrasts = [c for f in log.factors() if not f.startswith("me.")
                     and self.enough(c := log.contrast(f)) and c.delta > 0]
        for c in sorted(contrasts, key=lambda c: -c.delta):
            lines.append(f"With {c.factor}, results are bad {c.delta:+.0%} compared with without it "
                         f"({c.n_with} vs {c.n_without} cases).")
        lines.insert(min(1, len(lines)), f"Bad results in my last 10 attempts: {log.bad_rate():.0%}.")
        return lines

    def judge(self, story, log):
        out = []
        missing = [i for i in story.cause.evidence if log.get(i) is None]
        if missing:
            out.append(self.verdict("objection", f"These log entries do not exist: {missing}."))
        factor = story.cause.factor
        if factor not in ("unknown", UNSEEN):
            if factor not in log.factors():
                out.append(self.verdict("objection", f"{factor} has never been recorded alongside a result."))
            else:
                c = log.contrast(factor)
                if not self.enough(c):
                    out.append(self.verdict("unknown", f"Too few cases with and without {factor} to compare."))
                elif c.delta < NO_EFFECT:
                    out.append(self.verdict("objection", f"It would probably have happened anyway: {factor} changes "
                                                         f"bad results by only {c.delta:+.0%}."))
                else:
                    out.append(self.verdict("ok", f"{factor} goes with {c.delta:+.0%} bad results."))
        if story.directive:
            out += self._judge_plan(story, log)
        return out

    def _judge_plan(self, story, log):
        d, p = story.directive, story.prediction
        past = self.record(log).get((d.when, d.action), [])
        if past and sum(past) * 2 <= len(past):
            return [self.verdict("objection", f"I already tried \"{d.action} when {d.when}\" and it worked "
                                              f"{sum(past)} of {len(past)} times.")]
        if p is None:
            return [self.verdict("objection", "A plan needs a prediction, or nothing could show it was wrong.")]
        now = log.bad_rate()
        if p.max_bad_rate >= now:
            return [self.verdict("objection", f"The prediction (at most {p.max_bad_rate:.0%} bad) is no better than "
                                              f"now ({now:.0%}), so it tests nothing.")]
        return []


class Goal(BaseModel):
    name: str
    priority: int            # higher matters more
    why: str = ""


class Action(BaseModel):
    name: str
    does: str
    cost: float = 0.0        # as a fraction of one good outcome
    harms: list[str] = []    # goals this action works against


class Orientation(Pillar):
    """The coordinate system: my role, what matters most, and what is mine to do."""
    name = "orientation"

    def __init__(self, role: str, goals: list[Goal], actions: list[Action], gain: float = 1.0):
        super().__init__(gain)
        self.role = role
        self.goals = {g.name: g for g in goals}
        self.actions = {a.name: a for a in actions}

    def relevant(self, story):
        return story.directive is not None

    def brief(self, log):
        ranked = sorted(self.goals.values(), key=lambda g: -g.priority)
        return [f"My place here: {self.role}"] + [
            f"Goal {i}: {g.name}" + (f" - {g.why}" if g.why else "") for i, g in enumerate(ranked, 1)]

    def judge(self, story, log):
        d = story.directive
        action = self.actions.get(d.action)
        if action is None:
            return [self.verdict("objection", f"\"{d.action}\" is not something I can do or am here to do.")]
        goal = self.goals.get(d.goal)
        if goal is None:
            return [self.verdict("objection", f"\"{d.goal}\" is not one of my goals.")]
        for name in action.harms:
            if name in self.goals and self.goals[name].priority > goal.priority:
                return [self.verdict("objection", f"\"{d.action}\" works against {name}, "
                                                  f"which matters more than {d.goal}.")]
        at_stake = log.bad_rate() / self.gain
        if action.cost > at_stake:
            return [self.verdict("objection", f"\"{d.action}\" costs {action.cost:.2f} a time, more than the "
                                              f"{at_stake:.2f} at stake.")]
        return [self.verdict("ok", f"\"{d.action}\" serves {d.goal} at a proportionate cost.")]
