"""No-LLM novelty policy driven by the TKG, and the standalone ``cheap`` agent (RQ1 reference).

Paper: ``CheapPolicy`` / ``CheapAgent`` is the "Exploration Agent (no LLM)"; the CLI alias is ``explorer``.

Candidates from the visible state: interact(x,y) for every reachable non-floor tile, wait(3), and
goto to 3 random reachable floor tiles. Each scores 1 / (1 + tkg.count(ctx0)), where ctx0 is the
abstract situation the candidate would produce (memory.abstraction.predicted_ctx0); the highest
score wins (ties: seeded random), and with probability epsilon a uniform random candidate is
taken instead. Intents go through the shared Action reader like every other agent's.

``CheapAgent`` builds its TKG from the runner's ``on_transition`` hook (agent-visible data only)
and writes tkg.json; the TKG agent (tkg_agent.py) extends it with the memory check and the LLM.
Ported from the novelty agent on origin/cheap-agent-baseline (tile-visit counts -> TKG counts,
raw buttons -> intents).
"""
from __future__ import annotations

import random
from collections import Counter

from memory.abstraction import abstract, predicted_ctx0
from memory.reference import default_reference
from memory.tkg import TKG

from .action_reader import Intent, parse_intent, reachable_floor, valid_intents
from .agents import Decision


class CheapPolicy:
    """The Exploration Agent's action choice: prefer candidates whose situation the TKG has seen least.
    ``rng`` is the agent's private RNG; ``epsilon`` the random-choice rate; ``n_goto`` goto candidates."""
    def __init__(self, rng: random.Random, epsilon: float = 0.2, n_goto: int = 3):
        self.rng, self.epsilon, self.n_goto = rng, epsilon, n_goto

    def candidates(self, state: dict) -> list[Intent]:
        """Every reachable interact, wait(3), and goto to ``n_goto`` random reachable floor tiles."""
        out = [parse_intent(i) for i in valid_intents(state) if i.startswith("interact(")]
        out.append(parse_intent("wait(3)"))
        me = tuple(state["agent"]["pos"])
        floor = [p for p in reachable_floor(state) if p != me]
        out += [parse_intent(f"goto({x},{y})") for x, y in self.rng.sample(floor, min(self.n_goto, len(floor)))]
        return out

    def choose(self, state: dict, tkg: TKG) -> Intent:
        """-> the chosen intent (novelty score, or a uniform random candidate with prob. epsilon)."""
        cands = self.candidates(state)
        # epsilon-random: with probability epsilon (0.2) take a uniform random candidate, ignoring
        # novelty; otherwise the least-seen situation wins, ties broken by the same seeded RNG
        if self.rng.random() < self.epsilon:
            return self.rng.choice(cands)
        scores = [1.0 / (1 + tkg.count(predicted_ctx0(c, state))) for c in cands]
        best = max(scores)
        return self.rng.choice([c for c, s in zip(cands, scores) if s == best])


def build_transition(r, info: dict, prev_outcome: str | None, actor: str) -> dict:
    """A Transition node for one executed intent (ExecResult ``r``), from agent-visible data."""
    ev = r.event_records[-1] if r.event_records else None
    episode_key = f"{info['run']}#ep{info['episode']}"
    return {"id": f"t{info['global_step_start']}", "run": info["run"], "episode": info["episode"],
            "episode_key": episode_key, "global_step_start": info["global_step_start"],
            "global_step_end": info["global_step_end"], "intent": r.intent, "phase": info.get("phase"),
            **abstract(r.kind, ev, prev_outcome), "event_text": (ev or {}).get("text"),
            "actor": actor, "deviation": None, "escalated": False}


class CheapAgent:
    """The cheap policy alone: no LLM, TKG novelty counts, intents through the Action reader."""

    name = "cheap"
    action_space = "intent"

    def __init__(self, seed: int = 0, epsilon: float = 0.2, n_goto: int = 3, min_support: int = 3,
                 reference=True):
        self.rng = random.Random(seed)   # private: the env reseeds the global RNG on reset
        self.policy = CheapPolicy(self.rng, epsilon, n_goto)
        if reference is True:            # the game-manual rules (configs/reference_rules.yaml)
            reference = default_reference()
        self.tkg = TKG(min_support, reference=reference or None)
        self.ref_counts: Counter = Counter()            # match / mismatch / none
        self.mismatch_kinds: Counter = Counter()        # (rule, situation, observed) -> count
        self.env_steps = 0
        self.last_transition: dict | None = None
        self._actor = "cheap"            # who chose the decision being executed

    def act(self, obs_text: str, state: dict | None = None) -> Decision:
        """One decision = one intent chosen by ``CheapPolicy``."""
        self._actor = "cheap"
        return Decision(intents=[self.policy.choose(state, self.tkg)])

    def observe(self, executed, summary, results=None):
        pass

    def on_episode_reset(self):
        pass

    # -- memory ---------------------------------------------------------------------
    def assess(self, t: dict):
        """Memory check before ``t`` is added: -> (deviation dict | None, expectation id | None)."""
        return None, None

    def on_transition(self, r, prev_state, new_state, info) -> dict:
        """Runner hook after each executed intent: memory check, reference verdict, then add to the TKG.
        -> extra fields for the transitions.jsonl row."""
        ek = f"{info['run']}#ep{info['episode']}"
        t = build_transition(r, info, self.tkg.prev_outcome(ek), self._actor)
        t["deviation"], assessed = self.assess(t)   # memory check first (before the reference counts)
        self.tkg.judge_reference(t)
        self.ref_counts[t["reference_verdict"]] += 1
        if t["reference_verdict"] == "mismatch":
            self.mismatch_kinds[(t["reference_rule_id"], t["ctx0"], t["outcome"])] += 1
        self.tkg.add(t, prev_state, new_state, assessed)
        self.env_steps += r.n_steps
        self.last_transition = self.tkg.transitions[t["id"]]
        return {"actor": t["actor"], "deviation": t["deviation"],
                "reference_rule_id": t["reference_rule_id"], "reference_verdict": t["reference_verdict"]}

    def summary_fields(self) -> dict:
        """TKG size and game-manual match counts for summary.json."""
        n = sum(self.ref_counts.values())
        covered = self.ref_counts["match"] + self.ref_counts["mismatch"]
        return {"tkg_nodes": self.tkg.n_nodes, "tkg_edges": len(self.tkg.edges),
                "tkg_transitions": len(self.tkg.transitions),
                # Tom's compare_graphs as live metrics: game manual vs what the game did
                "reference_coverage": (covered / n) if n else None,
                "reference_match_rate": (self.ref_counts["match"] / covered) if covered else None,
                "reference_mismatches": self.ref_counts["mismatch"],
                "manual_mismatches": [{"rule": r, "situation": c, "observed": o, "count": k}
                                      for (r, c, o), k in self.mismatch_kinds.most_common(20)]}

    def write_artifacts(self, run_dir):
        """Write tkg.json into the run dir."""
        self.tkg.export_json(run_dir / "tkg.json")
