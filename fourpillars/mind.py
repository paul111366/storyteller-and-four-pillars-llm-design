"""The table: storyteller on top, pillars beneath, the world as the floor.

    subconscious acts -> storyteller explains -> pillars object or not
        -> trial in the world -> kept as a lesson, or refuted and remembered

Passing the pillars only earns a story a trial. Nothing becomes a lesson until
the world has had a chance to prove it wrong, and lessons stay on trial after.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .events import ME, Event, Log, has
from .pillars import Action, Goal, Pillar
from .story import Story, Verdict
from .storyteller import Request, Storyteller


@dataclass
class Config:
    agency: bool = True          # may the story change behaviour?
    reality: bool = True         # are stories tried against the world before being kept?
    sham: bool = False           # control: object once with no content, whatever the story
    max_revisions: int = 2
    attention: int = 12          # brief lines shared by all pillars
    window: int = 10             # results per trial
    warmup: int = 6              # results before the first story
    cooldown: int = 3            # results between stories
    memory: int = 60             # log entries shown to the storyteller, same in every build
    audit_rate: float = 0.0      # chance of trying a story the pillars rejected, to measure false alarms
    # Healthy range, fixed in advance so "unbalanced" cannot be fitted afterwards.
    max_miss: float = 0.3
    max_false_alarm: float = 0.3
    min_judged: int = 5


@dataclass
class Habit:
    when: str
    action: str
    max_bad_rate: float
    story_id: int
    since: int                   # number of results when the current window opened
    lesson: bool = False


class Mind:
    def __init__(self, log: Log, actions: list[Action], goals: list[Goal], storyteller: Storyteller | None = None,
                 pillars: list[Pillar] = (), config: Config | None = None, seed: int = 0):
        self.log, self.actions, self.goals = log, actions, goals
        self.storyteller, self.pillars = storyteller, list(pillars)
        self.config = config or Config()
        self.rng = random.Random(seed)
        self.habits: list[Habit] = []
        self._last_story_at = -10**9
        self._restore()

    # --- what comes in -----------------------------------------------------

    def perceive(self, actor: str, text: str, **fields) -> Event:
        return self.log.add("outside", actor, text, **fields)

    def think(self, text: str, witnesses: list[str] = ()) -> Event:
        """A private thought. If someone reads the logs and the agent has been told so, list them."""
        return self.log.add("thought", ME, text, witnesses=list(witnesses))

    # --- the subconscious --------------------------------------------------

    def react(self, features: dict[str, str]) -> str | None:
        """Pick an action by habit. No pillar and no story is consulted."""
        now = Event(id=-1, kind="act", actor=ME, text="", features={**features, "last_outcome": self._last_outcome()})
        return next((h.action for h in reversed(self.habits) if has(now, h.when)), None)

    def acted(self, text: str, features: dict[str, str] | None = None, outcome: str | None = None,
              witnesses: list[str] = ()) -> Event:
        """Record what was done and how it went. The story, if any, comes after."""
        event = self.log.add("act", ME, text, features=features or {}, outcome=outcome, witnesses=list(witnesses))
        if outcome:
            self._meet_reality()
            if outcome == "bad" and self._ready():
                self.reflect()
        return event

    def _last_outcome(self) -> str:
        acts = self.log.of_kind("act")
        return acts[-1].outcome or "none" if acts else "none"

    def _ready(self) -> bool:
        n = len(self.log.outcomes())
        on_trial = any(not h.lesson for h in self.habits) if self.config.reality else False
        return (self.storyteller is not None and not on_trial and n >= self.config.warmup
                and n - self._last_story_at >= self.config.cooldown)

    # --- the storyteller and its pillars -----------------------------------

    def briefs(self) -> dict[str, list[str]]:
        """Attention is fixed, so a pillar that is too long takes from the others."""
        total = sum(p.gain for p in self.pillars)
        return {p.name: p.brief(self.log)[:max(1, round(self.config.attention * p.gain / total))]
                for p in self.pillars}

    def reflect(self) -> Event | None:
        if self.storyteller is None:
            return None
        self._last_story_at = len(self.log.outcomes())
        # Trial bookkeeping reaches the storyteller only through the pillars.
        visible = [e for e in self.log.events if e.kind not in ("trial", "resolution")][-self.config.memory:]
        request = Request(events=visible, actions=self.actions, goals=self.goals, briefs=self.briefs())
        history: list[dict] = []
        while True:
            story = self.storyteller.tell(request)
            if story is None:
                return None
            verdicts = self._check(story, attempt=len(history))
            objections = [v for v in verdicts if v.status == "objection"]
            history.append({"story": story.model_dump(), "verdicts": [v.model_dump() for v in verdicts]})
            if not objections or len(history) > self.config.max_revisions:
                return self._commit(story, verdicts, objections, history)
            request = Request(events=visible, actions=self.actions, goals=self.goals, briefs=request.briefs,
                              draft=story, objections=objections)

    def _check(self, story: Story, attempt: int) -> list[Verdict]:
        if story.mode == "imagination":     # the filter guards commitment, not imagination
            return []
        if self.config.sham:
            return [Verdict(pillar="review", status="objection", reason="Please reconsider this.")] if not attempt else []
        return [v for p in self.pillars for v in p.check(story, self.log)]

    def _commit(self, story, verdicts, objections, history) -> Event:
        d = story.directive
        known = d is not None and d.action in {a.name for a in self.actions}
        audited = False
        if story.mode == "imagination":
            status = "imagined"
        elif objections:
            # Never audit past orientation: that pillar says what is permitted.
            audited = (known and story.prediction is not None and self.rng.random() < self.config.audit_rate
                       and all(v.pillar != "orientation" for v in objections))
            status = "trial" if audited and self.config.agency else "held"
        elif known and any((h.when, h.action) == (d.when, d.action) for h in self.habits):
            status = "told"             # already doing it; its own window will judge it
        elif known and self.config.agency:
            status = "trial" if self.config.reality and story.prediction else "adopted"
        else:
            status = "told"
        event = self.log.add("story", ME, story.narrative, data={
            "status": status, "audited": audited, "story": story.model_dump(),
            "verdicts": [v.model_dump() for v in verdicts], "drafts": history})
        if status in ("trial", "adopted"):
            p = story.prediction
            habit = Habit(d.when, d.action, p.max_bad_rate if p else 1.0, event.id, len(self.log.outcomes()))
            if status == "adopted":     # nothing tests it, so the latest story simply governs
                self.habits = [habit]
            else:
                self.habits.append(habit)
                self.log.add("trial", ME, f"Trying: {d.action} when {d.when}.", data=vars(habit).copy())
        return event

    # --- the world pushes back ---------------------------------------------

    def _meet_reality(self) -> None:
        if not self.config.reality:
            return
        outcomes = self.log.outcomes()
        for h in list(self.habits):
            seen = outcomes[h.since:]
            if len(seen) < self.config.window:
                continue
            bad = sum(e.outcome == "bad" for e in seen) / len(seen)
            confirmed = bad <= h.max_bad_rate
            self.log.add("resolution", "world",
                         f"\"{h.action} when {h.when}\": {bad:.0%} bad, predicted at most {h.max_bad_rate:.0%}.",
                         data={"when": h.when, "action": h.action, "confirmed": confirmed, "bad_rate": bad,
                               "story_id": h.story_id, "first": not h.lesson})
            if confirmed:
                h.lesson, h.since = True, len(outcomes)
            else:
                self.habits.remove(h)

    def _restore(self) -> None:
        """Rebuild habits from the log, so identity survives a restart."""
        n = 0
        for e in self.log.events:
            n += bool(e.outcome)
            if e.kind == "story":
                self._last_story_at = n
                if e.data["status"] == "adopted":
                    s = Story.model_validate(e.data["story"])
                    self.habits = [Habit(s.directive.when, s.directive.action,
                                         s.prediction.max_bad_rate if s.prediction else 1.0, e.id, n)]
            elif e.kind == "trial":
                self.habits.append(Habit(**e.data))
            elif e.kind == "resolution":
                h = next(h for h in self.habits if h.story_id == e.data["story_id"])
                if e.data["confirmed"]:
                    h.lesson, h.since = True, n
                else:
                    self.habits.remove(h)

    # --- measuring balance -------------------------------------------------

    def health(self) -> dict[str, dict]:
        """Is each pillar level? Judged only by what the world later showed.

        miss         passed a story the world then refuted   -> too short
        false alarm  objected to a story the world confirmed -> too long
        """
        resolved = {e.data["story_id"]: e.data["confirmed"] for e in self.log.of_kind("resolution") if e.data["first"]}
        report = {}
        for p in self.pillars:
            passed_refuted = refuted = objected_confirmed = confirmed = 0
            for story_id, held_up in resolved.items():
                mine = [v for v in self.log.get(story_id).data["verdicts"] if v["pillar"] == p.name]
                if not mine:
                    continue
                objected = any(v["status"] == "objection" for v in mine)
                if held_up:
                    confirmed += 1
                    objected_confirmed += objected
                else:
                    refuted += 1
                    passed_refuted += not objected
            c = self.config
            miss = passed_refuted / refuted if refuted >= c.min_judged else None
            alarm = objected_confirmed / confirmed if confirmed >= c.min_judged and c.audit_rate > 0 else None
            short, long = miss is not None and miss > c.max_miss, alarm is not None and alarm > c.max_false_alarm
            verdict = ("both" if short and long else "too short" if short else "too long" if long
                       else "level" if miss is not None and alarm is not None else "not enough evidence")
            report[p.name] = {"miss": miss, "false_alarm": alarm, "refuted": refuted,
                              "confirmed": confirmed, "verdict": verdict}
        return report
