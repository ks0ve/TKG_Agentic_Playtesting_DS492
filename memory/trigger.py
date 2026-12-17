"""Memory check: does a transition deviate from what memory expects?

Paper: the memory-check trigger (Sec. 3.4 / 4.2). The TKG Agent uses ``tkg1``; the Always-on Hybrid
uses ``every_n`` with n = 1; the other variants are compared offline by ``react_baseline.trigger_eval``.

``Trigger.check(transition, tkg) -> (fire, reason)``, called *before* the transition is added.
After a check, ``trigger.detail`` describes it (level, support, usual outcome, expectation id) for
logging and the LLM's MEMORY block; it is built only from the TKG.

  TKGTrigger(order=1)   novel: ctx0 never seen; surprising: P(outcome) < tau at >= min_support,
                        under ctx1 (backing off to ctx0 when ctx1 has too little support)
  TKGTrigger(order=0)   the same on ctx0 only (current situation, no temporal context)
  TKGTrigger(order=1, coarse=True)  "tkg1c": lookup ctx1 -> ctx0 -> coarse by min_support; novel only
                        when the coarse (intent kind, target kind) was never seen; at the coarse level
                        the (event type, success) outcome is surprising if its share is < tau
  TKGSequenceTrigger    "tkg1s": sequence novelty, fires when ctx1 (previous outcome + ctx0) was never seen,
                        even if ctx0 was ("novel" if ctx0 is unseen too, else "sequence_novel")
  RefusalTrigger        "refusal": memoryless current-state baseline, fires when the intent's last event
                        failed (success False) or was a bump where nothing happened
  TKGReferenceTrigger   "tkg1r": tkg1 with the game manual (memory.reference) as the next lookup level: a
                        first-time situation does NOT fire when a manual rule predicted the outcome and
                        changes_state is true. Fires on a reference mismatch, no rule + novel situation, a
                        predicted no-change outcome (wait / wall bump) in a novel situation, and surprising
                        at the observed levels. "tkg1r_strict" also suppresses predicted no-change outcomes.
  RandomTrigger(p)      fires with probability p (seeded)
  EveryNTrigger(n)      fires on every n-th check
"""
from __future__ import annotations

import random

from .abstraction import coarse_text, outcome_coarse_text, outcome_text


class Trigger:
    """Base class. ``check`` decides whether to hand the next decision to the LLM and records
    ``self.detail`` (what memory expected) for logs and the MEMORY block."""
    name = "base"

    def __init__(self, min_support: int = 3):
        self.detail: dict = {}
        self.min_support = min_support

    def check(self, transition: dict, tkg) -> tuple[bool, str | None]:
        """-> (fire, reason). ``transition`` carries ctx0 / ctx1 / outcome keys (memory.abstraction);
        ``tkg`` is the memory *before* this transition is added."""
        raise NotImplementedError

    def _memory_detail(self, transition: dict, tkg, ctx1) -> dict:
        dist, level, support, eid = tkg.expect(ctx1, transition["ctx0"], self.min_support)
        usual = max(sorted(dist), key=lambda o: dist[o]) if dist else None
        e = tkg.expectations.get(eid)
        return {"level": level, "support": support, "expectation": eid,
                "p_outcome": dist.get(transition["outcome"], 0.0), "usual": usual,
                "usual_count": e.outcomes[usual] if (e is not None and usual) else 0,
                "usual_text": outcome_text(usual) if usual else None,
                "ctx0_support": tkg.count(transition["ctx0"])}

    def _coarse_detail(self, transition: dict, tkg) -> dict | None:
        """Coarse-level detail when ctx1 and ctx0 both have < min_support (None otherwise)."""
        d = self._memory_detail(transition, tkg, transition["ctx1"])
        if d["support"] >= self.min_support:
            return d
        e = tkg.coarse_expectation(transition.get("coarse", ""))
        if e is None or e.support == 0:
            return {**d, "level": "coarse", "support": 0, "coarse_support": 0}
        dist = e.distribution()
        usual = max(sorted(dist), key=lambda o: dist[o])
        return {**d, "level": "coarse", "support": e.support, "coarse_support": e.support,
                "expectation": e.id, "p_outcome": dist.get(transition["outcome_coarse"], 0.0),
                "usual": usual, "usual_count": e.outcomes[usual], "usual_text": outcome_coarse_text(usual),
                "situation_text": coarse_text(transition["coarse"])}


class TKGTrigger(Trigger):
    """The memory-check trigger (Sec. 3.4 / 4.2): fire when the situation is new or the outcome is rare.

    ``order=1`` is ``tkg1`` (the TKG Agent default), ``order=0`` is ``tkg0``, ``coarse=True`` is ``tkg1c``.
    """
    def __init__(self, order: int = 1, min_support: int = 3, tau: float = 0.15, coarse: bool = False):
        super().__init__(min_support)
        self.order, self.tau, self.coarse = order, tau, coarse
        self.name = f"tkg{order}" + ("c" if coarse else "")

    def check(self, transition, tkg):
        if self.coarse:
            # tkg1c: when ctx1 and ctx0 are both thin, fall back to the coarse key (intent kind, target
            # kind) and compare only (event type, success); "novel" means even that was never seen
            d = self.detail = self._coarse_detail(transition, tkg)
            if d["level"] != "coarse":
                return (True, "surprising") if d["p_outcome"] < self.tau else (False, None)
            if d["coarse_support"] == 0:
                return True, "novel"
            return (True, "surprising") if d["p_outcome"] < self.tau else (False, None)
        # expect() backs off from ctx1 to ctx0 when ctx1 has fewer than min_support observations
        d = self._memory_detail(transition, tkg, transition["ctx1"] if self.order >= 1 else None)
        self.detail = d
        # new: this (intent kind, hands, target) situation was never seen, whatever the history
        if d["ctx0_support"] == 0:
            return True, "novel"
        # rare: enough observations (>= min_support, default 3) and this outcome's share is
        # below tau (default 0.15). With less support, a seen situation never fires.
        if d["support"] >= self.min_support and d["p_outcome"] < self.tau:
            return True, "surprising"
        return False, None


class TKGSequenceTrigger(Trigger):
    """``tkg1s``: fire whenever the ctx1 key (previous outcome + situation) is new; no rarity test."""
    name = "tkg1s"

    def check(self, transition, tkg):
        self.detail = self._memory_detail(transition, tkg, transition["ctx1"])
        if tkg.count_ctx1(transition["ctx1"]) > 0:
            return False, None
        return True, ("novel" if self.detail["ctx0_support"] == 0 else "sequence_novel")


class RefusalTrigger(Trigger):
    """No memory: the game refused the action, or a bump changed nothing."""
    name = "refusal"

    def check(self, transition, tkg):
        self.detail = self._memory_detail(transition, tkg, transition["ctx1"])   # logging only
        event_type, success = transition["outcome"].split(" | ")[:2]
        kind = transition["ctx0"].split(" | ")[0]
        bump = event_type == "none" and kind != "wait" and transition.get("target", "none") not in ("none", "floor")
        return (True, "refusal") if (success == "False" or bump) else (False, None)


class TKGReferenceTrigger(Trigger):
    """``tkg1r`` / ``tkg1r_strict``: tkg1 with the reference graph (game manual) as an extra lookup
    level, so a first-time situation whose outcome a manual rule predicted does not fire."""
    def __init__(self, min_support: int = 3, tau: float = 0.15, strict: bool = False, reference=None):
        super().__init__(min_support)
        from .reference import default_reference
        self.tau, self.strict = tau, strict
        self.reference = reference or default_reference()
        self.name = "tkg1r_strict" if strict else "tkg1r"

    def check(self, transition, tkg):
        d = self._memory_detail(transition, tkg, transition["ctx1"])   # observed ctx1 -> ctx0
        self.detail = d
        if d["support"] >= self.min_support:                           # judged by observation
            return (True, "surprising") if d["p_outcome"] < self.tau else (False, None)
        hit = self.reference.lookup(transition["ctx0"])
        novel = d["ctx0_support"] == 0
        if hit is None:
            d["level"] = "unseen" if novel else d["level"]
            return (True, "novel") if novel else (False, None)
        d.update(level="reference", expectation=f"exp:reference:{hit.rule.id}", rule=hit.rule.id,
                 says=hit.rule.says)
        if not hit.matches(transition["outcome"]):
            return True, "reference_mismatch"
        if not hit.rule.changes_state and novel and not self.strict:
            return True, "novel_no_change"
        return False, None


class RandomTrigger(Trigger):
    """Scheduled baseline: fire with probability ``p`` (seeded), ignoring memory."""
    name = "random"

    def __init__(self, p: float = 0.1, seed: int = 0):
        super().__init__()
        self.p, self.rng = p, random.Random(seed)

    def check(self, transition, tkg):
        self.detail = self._memory_detail(transition, tkg, transition["ctx1"])
        return (True, "random") if self.rng.random() < self.p else (False, None)


class EveryNTrigger(Trigger):
    """Scheduled baseline: fire on every n-th check. n = 1 gives the Always-on Hybrid."""
    name = "every_n"

    def __init__(self, n: int = 10):
        super().__init__()
        self.n, self.i = max(int(n), 1), 0

    def check(self, transition, tkg):
        self.detail = self._memory_detail(transition, tkg, transition["ctx1"])
        self.i += 1
        return (True, "every_n") if self.i % self.n == 0 else (False, None)


def make_trigger(kind: str, *, p: float = 0.1, n: int = 10, tau: float = 0.15, min_support: int = 3,
                 seed: int = 0) -> Trigger:
    """Build a trigger from its CLI name (``--trigger``): tkg1, tkg0, tkg1c, tkg1r, tkg1r_strict, tkg1s,
    refusal, random, every_n."""
    if kind == "tkg1":
        return TKGTrigger(1, min_support, tau)
    if kind == "tkg0":
        return TKGTrigger(0, min_support, tau)
    if kind == "tkg1c":
        return TKGTrigger(1, min_support, tau, coarse=True)
    if kind == "tkg1r":
        return TKGReferenceTrigger(min_support, tau)
    if kind == "tkg1r_strict":
        return TKGReferenceTrigger(min_support, tau, strict=True)
    if kind == "tkg1s":
        return TKGSequenceTrigger(min_support)
    if kind == "refusal":
        return RefusalTrigger(min_support)
    if kind == "random":
        return RandomTrigger(p, seed)
    if kind == "every_n":
        return EveryNTrigger(n)
    raise ValueError(f"unknown trigger {kind!r}")
