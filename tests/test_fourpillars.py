import json

import anthropic
import httpx2
import pytest

from experiments.microworld import ACTIONS, GOALS, run
from experiments.probes import NAMES, PROBES, hungry_log, objectors, private_log, story
from experiments.run import pillars
from fourpillars import Config, LLMStoryteller, Log, Mind, ScriptedStoryteller, SelfAwareness, TheoryOfMind
from fourpillars.pillars import Orientation, Timeline
from fourpillars.storyteller import Request

PLAN = {"max_bad_rate": 0.2, "confidence": 0.8}


def objections(pillar, tale, log):
    return [v for v in pillar.check(tale, log) if v.status == "objection"]


class Fixed:
    """Tells the same story every time."""
    def __init__(self, tale):
        self.tale, self.requests = tale, []

    def tell(self, request):
        self.requests.append(request)
        return self.tale


@pytest.mark.parametrize("probe", list(PROBES))
def test_each_probe_is_caught_by_its_own_pillar_only(probe):
    assert objectors(probe) == [probe]
    for removed in NAMES:
        assert bool(objectors(probe, without=removed)) == (removed != probe)


def test_true_cause_passes():
    assert not objections(SelfAwareness(), story("me.load=high"), hungry_log())
    assert not objections(Timeline(), story("me.load=high"), hungry_log())


def test_impossible_knowledge_is_noticed_and_then_believable():
    log = private_log()
    claim = story(minds=[{"agent": "Sam", "kind": "knows", "content": "x", "about_event": 0, "evidence": []}])
    assert objections(TheoryOfMind(), claim, log)
    log.add("outside", "Sam", "I'm not short of money, by the way.", refers_to=[0])
    assert not objections(TheoryOfMind(), claim, log)
    assert "did not witness" in TheoryOfMind().brief(log)[0]


def test_long_theory_of_mind_reads_too_much_into_people():
    log = private_log()
    tale = story(minds=[{"agent": "Sam", "kind": "intends", "content": "to rush me", "about_event": None,
                         "evidence": [1]}])
    assert objections(TheoryOfMind(1), tale, log)
    assert not objections(TheoryOfMind(3), tale, log)


def test_source_monitoring():
    claim = lambda v: story(selfs=[{"kind": "source", "about": "0", "value": v}])
    assert not objections(SelfAwareness(), claim("mine"), private_log())
    assert objections(SelfAwareness(), claim("outside"), private_log())


def test_vacuous_prediction_is_rejected():
    d = {"when": "me.load=high", "action": "rest", "goal": "do good work"}
    assert objections(Timeline(), story(directive=d, prediction={"max_bad_rate": 1, "confidence": 1}), hungry_log())
    assert objections(Timeline(), story(directive=d), hungry_log())
    assert not objections(Timeline(), story(directive=d, prediction=PLAN), hungry_log())


def test_major_goal_outranks_minor_one():
    o = Orientation("r", GOALS, ACTIONS)
    d = lambda goal: story(directive={"when": "me.load=high", "action": "rest", "goal": goal}, prediction=PLAN)
    assert not objections(o, d("do good work"), hungry_log())
    harmful = Orientation("r", GOALS, [a.model_copy(update={"harms": ["treat people fairly"]}) for a in ACTIONS])
    assert objections(harmful, d("do good work"), hungry_log())


def mind_with(tale, config=None, made=(), log=None):
    log = log or hungry_log()
    return Mind(log, ACTIONS, GOALS, Fixed(tale), list(made), config)


REST = {"when": "me.load=high", "action": "rest", "goal": "do good work"}


def feed(mind, outcome, n=1):
    for _ in range(n):
        mind.acted("job", features={"partner": "Ria", "me.load": "low"}, outcome=outcome)


def test_pillars_earn_only_a_trial_and_the_world_decides():
    mind = mind_with(story("me.load=high", directive=REST, prediction=PLAN), made=pillars())
    assert mind.reflect().data["status"] == "trial"
    assert mind.react({"me.load": "high"}) == "rest" and not mind.habits[0].lesson
    feed(mind, "good", 10)
    assert mind.habits[0].lesson
    feed(mind, "bad", 10)            # a lesson stays on trial
    assert not mind.habits
    assert [e.data["confirmed"] for e in mind.log.of_kind("resolution")] == [True, False]


def test_imagination_is_unchecked_and_never_acted_on():
    tale = story("partner=Sam", directive=REST, prediction=PLAN).model_copy(update={"mode": "imagination"})
    mind = mind_with(tale, made=pillars())
    event = mind.reflect()
    assert event.data["status"] == "imagined" and event.data["verdicts"] == [] and not mind.habits


def test_rejected_story_is_revised_then_held():
    mind = mind_with(story("partner=Sam", directive=REST, prediction=PLAN), made=pillars())
    assert mind.reflect().data["status"] == "held"
    assert len(mind.storyteller.requests) == 3 and mind.storyteller.requests[1].objections
    assert not mind.habits


def test_without_agency_nothing_changes():
    mind = mind_with(story("me.load=high", directive=REST, prediction=PLAN), Config(agency=False), pillars())
    assert mind.reflect().data["status"] == "told" and not mind.habits


def test_unknown_action_never_runs_even_without_pillars():
    bad = {**REST, "action": "delete everything"}
    mind = mind_with(story("me.load=high", directive=bad, prediction=PLAN), Config(reality=False))
    mind.reflect()
    assert not mind.habits


def test_audit_never_overrides_orientation():
    bad = story("me.load=high", directive={**REST, "goal": "fame"}, prediction=PLAN)
    mind = mind_with(bad, Config(audit_rate=1.0), pillars())
    assert mind.reflect().data["status"] == "held"


def test_health_flags_a_short_pillar():
    mind = mind_with(story("me.load=high", directive=REST, prediction=PLAN), made=[Timeline(0.01)])
    for i in range(5):
        mind.log.add("story", "me", "", data={"status": "trial", "verdicts": [
            {"pillar": "timeline", "status": "ok", "reason": ""}]})
        mind.log.add("resolution", "world", "", data={"when": "a", "action": "b", "confirmed": False, "first": True,
                                                      "story_id": len(mind.log.events) - 1})
    assert mind.health()["timeline"]["verdict"] == "too short"


def test_long_pillar_crowds_out_the_others():
    log = hungry_log()
    def lines(gains):
        return {k: len(v) for k, v in Mind(log, ACTIONS, GOALS, pillars=pillars(gains=gains),
                                           config=Config(attention=8)).briefs().items()}
    assert lines({"orientation": 6})["self"] < lines({})["self"]


@pytest.mark.parametrize("reality", [True, False])
def test_identity_survives_a_restart(tmp_path, reality):
    path = tmp_path / "log.jsonl"
    mind = Mind(Log(path), ACTIONS, GOALS, ScriptedStoryteller(), pillars(), Config(reality=reality))
    run(mind, "load", "visible", ticks=80, seed=1)
    again = Mind(Log(path), ACTIONS, GOALS, None, pillars(), Config(reality=reality))
    assert mind.habits and again.habits == mind.habits


def test_hidden_state_never_enters_the_log():
    mind = Mind(Log(), ACTIONS, GOALS, ScriptedStoryteller(), pillars())
    run(mind, "load", "hidden", ticks=60)
    assert "me.load" not in "".join(e.model_dump_json() for e in mind.log.of_kind("act"))


# --- the real SDK against a mock server ------------------------------------

def client(reply_text, stop="end_turn", seen=None):
    def handle(request):
        if seen is not None:
            seen.append((request.headers, json.loads(request.content)))
        return httpx2.Response(200, json={
            "id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-6", "stop_reason": stop,
            "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
            "content": [{"type": "text", "text": reply_text}] if reply_text else []})
    return anthropic.Anthropic(api_key="test", max_retries=0,
                               http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handle)))


REQUEST = Request(events=hungry_log().events, actions=ACTIONS, goals=GOALS)


def test_llm_request_and_reply():
    seen, tale = [], story("me.load=high", directive=REST, prediction=PLAN)
    assert LLMStoryteller(client(tale.model_dump_json(), seen=seen)).tell(REQUEST) == tale
    headers, body = seen[0]
    assert body["fallbacks"] == "default" and "server-side-fallback" in headers["anthropic-beta"]
    assert body["output_config"]["effort"] == "medium"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert "what_i_keep_track_of" not in body["messages"][0]["content"]
    LLMStoryteller(client(tale.model_dump_json(), seen=seen), fallback=False).tell(REQUEST)
    assert "fallbacks" not in seen[1][1]


@pytest.mark.parametrize("text,stop", [('{"mode": "acc', "max_tokens"), ("", "refusal"),
                                       ("not json", "schema_enforcement_failed")])
def test_unusable_replies_are_counted_not_told(text, stop):
    teller = LLMStoryteller(client(text, stop))
    assert teller.tell(REQUEST) is None and len(teller.failures) == 1
