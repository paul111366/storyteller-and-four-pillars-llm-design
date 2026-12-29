# Four pillars, with an LLM as the storyteller

An implementation of *The Storyteller and the Four Pillars*. The LLM tells the
story. The pillars are ordinary code that checks the story against a record of
what happened. The world decides whether it was right.

```
subconscious acts ─► storyteller explains ─► pillars object? ─► trial in the world ─► lesson
   (habits, code)        (LLM)        ▲          │ yes                │ failed
                                      └─ revise ─┘                    └─► removed, and remembered
```

## How the theory maps to the code

| Theory | Code | What it does |
|---|---|---|
| Subconscious acts first | `Mind.react` | Picks an action by habit. The storyteller is not consulted. |
| Storyteller | `LLMStoryteller` | Explains bad outcomes afterwards; may give a directive with a prediction. |
| 1. Self-awareness | `SelfAwareness` | Own readings, success rates, whose thought it was. Objects when one of its own states explains a result better than the person blamed. |
| 2. Theory of mind | `TheoryOfMind` | What each person can know, computed from what they witnessed. Flags impossible knowledge (Amy's "you read my mind" case). Wants evidence before crediting intentions. |
| 3. Continuity and projection | `Timeline` | "Would it have happened anyway?", what was tried before, and whether a prediction could fail. |
| 4. Existential orientation | `Orientation` | Role, ranked goals, permitted actions, and cost against what is at stake. |
| Filter guards commitment, not imagination | `mode: "imagination"` | Logged, never checked, never acted on. |
| Pillars used when needed | `Pillar.relevant` | A pillar runs only if the story makes a claim in its area. |
| Real-world friction | `Mind._meet_reality` | A story that passes gets a trial. Only results turn it into a lesson, and lessons stay on trial. |
| Agency | `Config.agency` | Off = the storyteller can explain but change nothing. |
| Too short / too long | `gain` on each pillar | Sets evidence needed and share of a fixed attention budget. |
| Measuring balance | `Mind.health()` | Passed stories the world refuted = too short. Objected to stories the world confirmed = too long. Limits are fixed in `Config`. |

## Run it

```bash
pip install -e ".[dev]"
pytest
python -m experiments.probes          # does each pillar catch its own kind of false story?
python -m experiments.run             # scripted stand-in, free

ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m experiments.run --live --builds current_amy new_amy --causes load --seeds 1 --out runs/first
```

**The scripted storyteller is not evidence for the theory.** It can do nothing
but follow objections, so a build with pillars beats one without by design. It
only shows that the machinery works.

## Experiments

| Test in the theory | Command |
|---|---|
| Four builds, plus two controls | `--live` |
| Hidden cause | `--sensor hidden`; hide, reveal, hide again: `--sensor cycle` |
| False cause given | `--hint false` against `--hint true` |
| Agency | compare `new_amy` with `explain_only` |
| One pillar at a time | `--builds no_self no_others no_timeline no_orientation` |
| Is the world needed? | compare `new_amy` with `no_reality` |

`sham_review` gets one empty "please reconsider". If it does as well as
`new_amy`, a second attempt was what helped, not the pillars.

Every storyteller build gets the same instructions and the same raw log. The
true cause varies between runs, so always blaming yourself does not score well.
Model fallback is off in experiments, so one model tells every story.

## Connecting Amy

```python
from fourpillars import *

mind = Mind(Log("amy.jsonl"), ACTIONS, GOALS, LLMStoryteller(),
            [SelfAwareness(), TheoryOfMind(), Timeline(), Orientation("who Amy is", GOALS, ACTIONS)])

mind.think("I wonder if Sam is worried about money.")        # private: no witnesses
mind.perceive("Sam", "I'm not worried about money, you know.",
              witnesses=["Sam"], refers_to=[0])              # shows knowledge of entry 0
mind.acted("Answered curtly.", features={"with": "Sam", "me.fatigue": "high"},
           outcome="bad", witnesses=["Sam"])                 # may trigger a story
mind.react({"with": "Sam", "me.fatigue": "high"})            # an action name, or None
```

Amy's code has to supply three things: `features` (the circumstances, with her
own states under `me.`), `outcome` (whether it went well), and `refers_to` (when
someone reveals knowledge of an earlier entry). If you read her private
thoughts and have told her, pass `witnesses=["Sam"]` to `think`.

## Known limits

- `plain` and `pillars_only` score the same in the small world by construction:
  with no storyteller, nothing acts on what the pillars know.
- The small world does not exercise theory of mind or orientation. Only the
  probes do.
- `Timeline` compares rates; it does not prove causes. It can mistake
  coincidence for a pattern in small samples.
- When a trial and a lesson overlap, both are judged on the same results.
- Outcomes are only "good" or "bad", and each pillar sees only recorded facts.
- False alarms can be measured only with `audit_rate` above 0, which sometimes
  tries a story the pillars rejected (never one orientation rejected).
- Passing these tests would show function, not experience.
