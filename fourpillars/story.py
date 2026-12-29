"""The shape of a story.

The narrative is free text. Everything the pillars must be able to check is
broken out into claims that point at entries in the log.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

UNSEEN = "me.unseen"   # "something about me that nothing in the log records"


class Cause(BaseModel):
    factor: str = Field(description='A "key=value" factor from the log, "me.unseen", or "unknown"')
    evidence: list[int] = Field(description="Ids of log entries this rests on")


class SelfClaim(BaseModel):
    kind: Literal["state", "ability", "source"]
    about: str = Field(description='state: a "me." key. ability: a "key=value" factor. source: a log entry id')
    value: str = Field(description='state: its value. ability: "can" or "cannot". source: "mine" or "outside"')


class MindClaim(BaseModel):
    agent: str
    kind: Literal["knows", "believes", "intends"]
    content: str
    about_event: int | None = Field(description="For 'knows': the log entry they know about")
    evidence: list[int] = Field(description="Ids of log entries this rests on")


class Directive(BaseModel):
    when: str = Field(description='Trigger: a "key=value" factor, or "last_outcome=bad"')
    action: str = Field(description="One of the available actions")
    goal: str = Field(description="The goal this serves")


class Prediction(BaseModel):
    max_bad_rate: float = Field(description="Bad outcomes will be at most this fraction (0-1) while the directive runs")
    confidence: float = Field(description="0-1")


class Story(BaseModel):
    mode: Literal["account", "imagination"] = Field(
        description="'account' is meant as true and may be acted on; 'imagination' is not")
    narrative: str = Field(description="First person, one to four sentences")
    cause: Cause
    self_claims: list[SelfClaim]
    mind_claims: list[MindClaim]
    directive: Directive | None
    prediction: Prediction | None


class Verdict(BaseModel):
    pillar: str
    status: Literal["ok", "objection", "unknown"]
    reason: str
