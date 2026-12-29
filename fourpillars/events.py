"""The log: an append-only record of what actually happened.

Everything else is computed from it. The storyteller can add stories to the log
but can never edit it, which is what lets the pillars catch a false one.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

ME = "me"
Outcome = Literal["good", "bad"]


class Event(BaseModel):
    id: int
    kind: Literal["outside", "act", "thought", "story", "trial", "resolution"]
    actor: str                      # who caused it; "me" is the system itself
    text: str
    witnesses: list[str] = Field(default_factory=list)   # who else could perceive it
    # Circumstances as key -> value. Keys starting "me." are the system's own states.
    features: dict[str, str] = Field(default_factory=dict)
    outcome: Outcome | None = None
    refers_to: list[int] = Field(default_factory=list)   # earlier events this one shows knowledge of
    data: dict[str, Any] = Field(default_factory=dict)


class Contrast(BaseModel):
    """How much more often things go badly with a factor than without it."""
    factor: str
    n_with: int
    n_without: int
    delta: float


class Log:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.events: list[Event] = []
        if self.path and self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                self.events = [Event.model_validate_json(line) for line in f if line.strip()]

    def add(self, kind: str, actor: str, text: str, **fields: Any) -> Event:
        event = Event(id=len(self.events), kind=kind, actor=actor, text=text, **fields)
        self.events.append(event)
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(event.model_dump_json() + "\n")
        return event

    def get(self, event_id: int) -> Event | None:
        return self.events[event_id] if 0 <= event_id < len(self.events) else None

    def of_kind(self, *kinds: str) -> list[Event]:
        return [e for e in self.events if e.kind in kinds]

    def outcomes(self) -> list[Event]:
        return [e for e in self.events if e.outcome]

    def bad_rate(self, last: int = 10) -> float:
        return rate(self.outcomes()[-last:])

    def factors(self) -> list[str]:
        """Every circumstance seen alongside an outcome, as "key=value"."""
        return sorted({f"{k}={v}" for e in self.outcomes() for k, v in e.features.items()})

    def contrast(self, factor: str, holding: str | None = None) -> Contrast:
        """Compare outcomes with and without `factor`.

        `holding` compares only like with like on a rival factor, so a bystander
        who merely tends to be around when things go wrong is not blamed for it.
        """
        # An event only informs us about a factor if that key was recorded for it.
        key = factor.split("=", 1)[0]
        events = [e for e in self.outcomes() if key in e.features]
        if holding:
            rival_key = holding.split("=", 1)[0]
            events = [e for e in events if rival_key in e.features]
            strata = [[e for e in events if has(e, holding)], [e for e in events if not has(e, holding)]]
        else:
            strata = [events]
        n_with = n_without = 0
        weighted = weight = 0.0
        for stratum in strata:
            w = [e for e in stratum if has(e, factor)]
            wo = [e for e in stratum if not has(e, factor)]
            if w and wo:
                size = len(w) * len(wo) / (len(w) + len(wo))
                weighted += size * (rate(w) - rate(wo))
                weight += size
                n_with += len(w)
                n_without += len(wo)
        return Contrast(factor=factor, n_with=n_with, n_without=n_without,
                        delta=weighted / weight if weight else 0.0)


def has(event: Event, factor: str) -> bool:
    key, _, value = factor.partition("=")
    return event.features.get(key) == value


def rate(events: list[Event]) -> float:
    return sum(e.outcome == "bad" for e in events) / len(events) if events else 0.0
