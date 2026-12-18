"""TKG arm: cheap policy by default, the LLM only when memory says something deviated.

Paper: the "TKG Agent" (``--agent tkg``, trigger tkg1). The same class with ``--trigger every_n
--trigger-n 1 --max-consecutive-llm 0`` is the "Always-on Hybrid". The cheap policy is the paper's
Exploration Agent (cheap_policy.py).

Phase 1 (the first ``warmup_steps`` env steps): the cheap policy acts and fills the TKG; no memory
check, no LLM. With ``warmup_steps=0`` there is no phase 1: memory starts empty, building and testing
interleave from step 1, and a novel situation escalates on first sight. Phase 2, after every executed intent: memory check (``memory.trigger``) against the
TKG, then the transition is added. When the check fires, the next decision goes to the LLM, which
keeps control for up to ``investigate_k`` decisions (refreshed if it fires again, but never more than
``max_consecutive_llm`` in a row, 0 = no cap: then control returns, logged as trigger_reason "cap_release") or
hands back early with ``Action: resume``; otherwise the cheap policy acts.

The LLM call is a vanilla ReAct turn (same system prompt, same turn template; the history is the
last 10 transitions, cheap ones marked ``[auto-explorer]``) plus one MEMORY block built only from the
TKG: what the automatic explorer just did, and an instruction to investigate variations.
Bug reports go through the runner's reproduction protocol unchanged; reproduction decisions are the
LLM's, and with ``repro_path`` the prompt adds the recorded path: the reported episode's transitions
from the reset up to the report, from the TKG. Nothing here sees the oracle.
"""
from __future__ import annotations

import re
from collections import Counter

from memory.abstraction import outcome_text
from memory.trigger import TKGTrigger, Trigger

from .agents import Decision, ReActAgent
from .cheap_policy import CheapAgent

_RESUME = re.compile(r"^[\s*#>_`-]*action[\s*_`]*[:=：]\s*[*_`]*\s*resume\b", re.IGNORECASE | re.MULTILINE)
MAX_PATH_LINES = 40
DEFAULT_INVESTIGATE_K = 1   # was 3 in v1; 1 keeps projected LLM calls low (trigger_eval)


INVESTIGATE = ("This situation is new or unusual for the memory. Investigate it: try related variations "
               "(other items, stations, or item states) to probe whether the game handles them correctly. "
               "Report a bug only if behaviour looks wrong. Reply 'Action: resume' when done.")


def expectation_line(t: dict, lookup: dict) -> str:
    """'Memory expected: <outcome> (from <source>). This time: <outcome>.', from the expectation used
    (TKG.lookup order: observed ctx1 -> observed ctx0 -> the game manual -> nothing)."""
    if lookup["level"] == "reference":
        expected, source = lookup["hit"].rule.says, "the game manual"
    elif lookup["dist"]:
        usual = max(sorted(lookup["dist"]), key=lambda o: lookup["dist"][o])
        n = round(lookup["dist"][usual] * lookup["support"])
        expected, source = outcome_text(usual), f"observed, seen {n} time{'s' if n != 1 else ''}"
    else:
        expected, source = "nothing", "nothing: first time"
    return f"Memory expected: {expected} (from {source}). This time: {outcome_text(t['outcome'])}."


def memory_block(t: dict, lookup: dict | None = None) -> str:
    """MEMORY block for the LLM, built only from the TKG: who acted (intent -> event text), the
    expectation that was used, then the fixed investigation instruction."""
    who = "You just did" if t.get("actor") == "llm" else "The automatic explorer (not you) just did"
    event = (t.get("event_text") or "nothing happened").rstrip(".")
    lines = [f"MEMORY: {who}: {t['intent']} -> {event}."]
    if lookup is not None:
        lines.append(expectation_line(t, lookup))
    return "\n".join(lines + [INVESTIGATE])


NEW_SITUATION = "This situation is new or unusual for the memory."
ROUTINE = "Routine check-in: the memory did not flag this step; it fires on a fixed schedule."
ROUTINE_REASONS = ("every_n", "random")      # triggers that fire regardless of what the memory says


def memory_block_for(t: dict, lookup: dict | None, reason: str | None) -> str:
    """The MEMORY block for a trigger reason. Scheduled triggers replace only the opening sentence of
    the instruction; every other reason gets memory_block's text, which tkg_v1 freezes, unchanged."""
    block = memory_block(t, lookup)
    if reason not in ROUTINE_REASONS:
        return block
    return block[:-len(INVESTIGATE)] + INVESTIGATE.replace(NEW_SITUATION, ROUTINE, 1)


def path_block(path: list[dict]) -> str:
    """The recorded path of the reported episode, one compact line per executed intent."""
    lines = [f"{i}. {t['intent']} -> {t.get('event_text') or 'nothing'}" for i, t in enumerate(path, 1)]
    if len(lines) > MAX_PATH_LINES:
        lines = [f"(... {len(lines) - MAX_PATH_LINES} earlier steps)"] + lines[-MAX_PATH_LINES:]
    return ("RECORDED PATH (from your memory: what you did in the reported episode, from the kitchen "
            "reset up to the report):\n" + ("\n".join(lines) or "(no steps before the report)"))


class TKGAgent(CheapAgent):
    """The TKG Agent: the Exploration Agent acts; after a memory-check fire the next decision(s) go
    to a ReAct LLM turn with a MEMORY block. ``llm`` is an ``llm.py`` backend, ``trigger`` a
    ``memory.trigger.Trigger`` (default tkg1)."""
    name = "tkg"
    action_space = "intent"

    def __init__(self, llm, seed: int = 0, trigger: Trigger | None = None, warmup_steps: int = 0,
                 investigate_k: int = DEFAULT_INVESTIGATE_K, repro_path: bool = True, history: int = 10, min_support: int = 3,
                 max_consecutive_llm: int = 6, warn=print):
        super().__init__(seed, min_support=min_support)
        self.react = ReActAgent(llm, history=history, warn=warn, action_space="intent")
        self.system = self.react.system
        self.trigger = trigger or TKGTrigger(1, min_support)
        self.warmup_steps, self.investigate_k, self.repro_path = warmup_steps, investigate_k, repro_path
        self.investigate_left = 0
        self.pending_reason: str | None = None   # the trigger reason that started / refreshed control
        self.memory: str | None = None           # current MEMORY block
        self.repro_block: str | None = None
        self.escalations = self.checks = self.fires = self.llm_decisions = self.resumes = 0
        self.reasons: Counter = Counter()
        self.max_consecutive_llm = max_consecutive_llm
        self.consecutive_llm = 0                 # investigation decisions in a row (across refreshes)
        self.cap_releases = 0
        self.explorer_decisions_unprompted = 0   # no check to act on: the run start, the decision after a repro attempt
        self._unprompted = True                  # the next non-reproduction decision is such a decision
        self._decision_reason: str | None = None  # trigger_reason of the decision being executed

    @property
    def in_repro(self) -> bool:
        """True while a reproduction attempt is running."""
        return self.react.repro_report is not None

    # -- memory check (called by on_transition before the transition is added) ---------
    def assess(self, t: dict):
        """Memory check on transition ``t`` (before it is added). On a fire, arms the LLM for
        ``investigate_k`` decisions. -> (deviation dict | None, expectation id | None)."""
        if self.env_steps < self.warmup_steps:      # phase 1: fill the TKG only
            return None, None
        # the expectation in lookup order (observed ctx1 -> ctx0 -> reference -> unseen): ASSESSED_AGAINST
        # target and the MEMORY block's "Memory expected" line
        lookup = self.tkg.lookup(t["ctx1"], t["ctx0"], self.trigger.min_support)
        fire, reason = self.trigger.check(t, self.tkg)
        d = self.trigger.detail
        deviation = {"fire": fire, "reason": reason, "score": round(1.0 - d.get("p_outcome", 0.0), 4),
                     "p_outcome": round(d.get("p_outcome", 0.0), 4), "level": d.get("level"),
                     "support": d.get("support"), "usual": d.get("usual"),
                     "counted": not self.in_repro}
        if not self.in_repro:
            self.checks += 1
            if fire:
                self.fires += 1
                self.reasons[reason] += 1
                if self.investigate_left == 0:
                    self.escalations += 1
                    t["escalated"] = True
                self.investigate_left = self.investigate_k
                self.pending_reason = reason
                self.memory = memory_block_for(t, lookup, reason)
        return deviation, lookup["id"]

    # -- acting -------------------------------------------------------------------------
    def act(self, obs_text: str, state: dict | None = None) -> Decision:
        """Pick the next decision: the LLM during reproduction or investigation, else the Exploration Agent."""
        if self.in_repro:
            reason, block = "repro", self.repro_block
        elif self.investigate_left > 0 and 0 < self.max_consecutive_llm <= self.consecutive_llm:
            # cap (0 = no cap): hand control back however often the trigger restarted k
            self.investigate_left, self.memory, self.pending_reason = 0, None, None
            self.cap_releases += 1
            self.consecutive_llm = 0
            d = super().act(obs_text, state)
            self._decision_reason = "cap_release"
            return d
        elif self.investigate_left > 0:
            # investigation: the LLM decides this turn; a re-fire during it resets investigate_left to k
            reason, block = self.pending_reason or "investigate", self.memory
            self.pending_reason = None
            self.investigate_left -= 1
            self.consecutive_llm += 1
        else:
            self.consecutive_llm = 0
            self._decision_reason = None
            if self._unprompted:
                self.explorer_decisions_unprompted += 1
                self._unprompted = False
            return super().act(obs_text, state)
        self._decision_reason = reason
        self.react.extra_block = block
        d = self.react.act(obs_text, state)
        self.react.extra_block = None
        self.llm_decisions += 1
        rec = d.llm_call
        rec["trigger_reason"] = reason
        rec["resumed"] = False
        # "Action: resume" hands control back at once: this decision is the Exploration Agent's
        if reason != "repro" and _RESUME.search(rec["response"] or ""):
            rec.update(resumed=True, parse_error=None, parse_note="resume: control back to the cheap policy")
            self.react.remind_format = False
            self.investigate_left, self.memory, self.resumes = 0, None, self.resumes + 1
            self.consecutive_llm = 0
            self._actor, self._decision_reason = "cheap", None
            return Decision(llm_call=rec, intents=[self.policy.choose(state, self.tkg)])
        if self.investigate_left == 0 and reason != "repro":
            self.memory = None
        self._actor = "llm"
        return d

    def on_transition(self, r, prev_state, new_state, info) -> dict:
        """Runner hook: CheapAgent's TKG update plus the trigger_reason of the decision."""
        out = super().on_transition(r, prev_state, new_state, info)
        return {**out, "trigger_reason": self._decision_reason}

    def observe(self, executed, summary, results=None):
        """Add the executed decision to the LLM history (Exploration Agent turns marked [auto-explorer])."""
        if self._actor == "llm":
            self.react.observe(executed, summary, results)
        else:
            self.react.observe_auto(executed, summary, results)

    # -- episode / reproduction hooks ---------------------------------------------------
    def on_episode_reset(self):
        self.react.on_episode_reset()

    def on_repro_start(self, report: str, steps: int):
        """Reproduction hook: end any investigation and prepare the recorded-path block."""
        last = self.last_transition
        path = self.tkg.episode_path(last["episode_key"], upto=last["id"]) if last else []
        self.repro_block = path_block(path) if self.repro_path else None
        self.investigate_left, self.memory, self.pending_reason = 0, None, None
        self.consecutive_llm = 0
        self.react.on_repro_start(report, steps)

    def on_repro_tick(self, steps_left: int):
        self.react.on_repro_tick(steps_left)

    def on_repro_end(self):
        self._unprompted = True
        self.repro_block = None
        self.react.on_repro_end()

    def summary_fields(self) -> dict:
        """TKG-agent fields for summary.json (escalations, trigger fire rate, ...)."""
        return {**super().summary_fields(),
                "warmup_steps": self.warmup_steps, "trigger": self.trigger.name,
                "investigate_k": self.investigate_k, "repro_path": self.repro_path,
                "escalations": self.escalations, "llm_decisions": self.llm_decisions,
                "llm_resumes": self.resumes, "max_consecutive_llm": self.max_consecutive_llm,
                "cap_releases": self.cap_releases, "explorer_decisions_unprompted": self.explorer_decisions_unprompted,
                "trigger_checks": self.checks, "trigger_fires": self.fires,
                "trigger_fire_rate": (self.fires / self.checks) if self.checks else None,
                "deviation_reasons": dict(sorted(self.reasons.items()))}
