"""
Agentic Workflow for VibeFinder.

Implements a multi-step reasoning loop with observable intermediate steps:

  [PLAN]     Extract intent; derive checkable thresholds from user language.
  [RETRIEVE] Query the recommender catalog with current preferences.
  [CHECK]    Verify the top result meets the plan's objectives.
  [ADJUST]   If check fails: switch to an energy-weighted scoring mode and retry.
             Maximum 2 adjustment iterations to prevent runaway loops.
  [RESPOND]  Generate a personalised Claude explanation of the final results.

Each step prints a labelled trace to the console so every decision is visible
and auditable — the defining property of an agentic system vs. a black box.

Run via:
    python -m src.main --agent
"""

import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent))

from ai_interface import MusicAssistant
from recommender import recommend_songs, SCORING_MODES

logger = logging.getLogger(__name__)

_MAX_ADJUST_ITERATIONS = 2

# Energy thresholds: if the user requests high/low energy, the top result
# must meet this threshold; otherwise the agent switches scoring mode.
_HIGH_ENERGY_REQUEST  = 0.70   # user asked for energy > this
_HIGH_ENERGY_FLOOR    = 0.65   # top song must have energy >= this
_LOW_ENERGY_REQUEST   = 0.45   # user asked for energy < this
_LOW_ENERGY_CEILING   = 0.60   # top song must have energy <= this


@dataclass
class AgentStep:
    """One entry in the reasoning trace."""
    label: str
    message: str
    data: Optional[Dict] = None


@dataclass
class AgentResult:
    """Everything the agent produced in one run."""
    prefs: Dict
    final_mode: str
    recommendations: List[Tuple]
    explanation: str
    trace: List[AgentStep] = field(default_factory=list)
    adjustments: int = 0
    objectives_met: bool = True


class VibefinderAgent:
    """
    Agentic reasoning loop that wraps MusicAssistant with self-checking
    and mode-adjustment logic.

    Parameters
    ----------
    catalog_path : str   Path to songs.csv.
    style        : str   "default" or "critic" — passed to MusicAssistant.
    verbose      : bool  Print the reasoning trace to stdout while running.
    """

    def __init__(self, catalog_path: str, style: str = "default", verbose: bool = True):
        self.assistant = MusicAssistant(catalog_path, style=style, use_context=True)
        self.verbose   = verbose
        logger.info("VibefinderAgent initialised (style=%s, verbose=%s)", style, verbose)

    # ── trace printer ─────────────────────────────────────────────────────────

    def _log(self, label: str, message: str, data: Optional[Dict] = None) -> AgentStep:
        step = AgentStep(label=label, message=message, data=data)
        if self.verbose:
            indent = "  "
            print(f"\n{indent}[{label:<8}] {message}")
            if data:
                for k, v in data.items():
                    print(f"{indent}           {k}: {v}")
        logger.debug("[%s] %s | %s", label, message, data)
        return step

    # ── planning ──────────────────────────────────────────────────────────────

    def _plan(self, prefs: Dict) -> Dict:
        """
        Derive checkable energy objectives from the extracted preferences.

        Returns an objectives dict with optional 'min_energy' / 'max_energy' keys.
        If neither is set, the first retrieval is always accepted.
        """
        objectives = {}
        energy = prefs.get("energy", 0.5)

        if energy > _HIGH_ENERGY_REQUEST:
            objectives["min_energy"] = _HIGH_ENERGY_FLOOR
            objectives["energy_label"] = f"high (>{_HIGH_ENERGY_REQUEST:.0%})"
        elif energy < _LOW_ENERGY_REQUEST:
            objectives["max_energy"] = _LOW_ENERGY_CEILING
            objectives["energy_label"] = f"low (<{_LOW_ENERGY_REQUEST:.0%})"

        return objectives

    # ── self-check ────────────────────────────────────────────────────────────

    def _check(self, top_result: Tuple, objectives: Dict) -> Tuple[bool, str]:
        """
        Return (passed: bool, reason: str).

        Checks whether the top-ranked song meets the plan's energy objectives.
        If no objectives were set, the check always passes.
        """
        if not objectives:
            return True, "no energy objective set — accepting first retrieval"

        song   = top_result[0]
        energy = song["energy"]
        title  = song["title"]

        if "min_energy" in objectives and energy < objectives["min_energy"]:
            return False, (
                f"'{title}' energy={energy:.2f} is below minimum "
                f"{objectives['min_energy']:.2f}. "
                f"Categorical genre+mood weights likely overrode the numeric energy signal."
            )

        if "max_energy" in objectives and energy > objectives["max_energy"]:
            return False, (
                f"'{title}' energy={energy:.2f} is above maximum "
                f"{objectives['max_energy']:.2f}. "
                f"Categorical weights pulled in a higher-energy song than intended."
            )

        return True, f"'{title}' energy={energy:.2f} meets objective {objectives.get('energy_label', '')}"

    # ── adjustment ────────────────────────────────────────────────────────────

    def _adjust_mode(self, current_mode: str, objectives: Dict) -> str:
        """
        Choose a better scoring mode when the self-check fails.

        - If an energy objective was violated → switch to energy_focused
          (energy weight 5.0 vs. 2.0 in balanced) to override categorical dominance.
        - Falls back to genre_first if already in energy_focused.
        """
        if current_mode != "energy_focused":
            return "energy_focused"
        return "genre_first"   # last-resort fallback

    # ── main loop ─────────────────────────────────────────────────────────────

    def run(self, user_message: str) -> AgentResult:
        """
        Execute the full PLAN→RETRIEVE→CHECK→(ADJUST→RETRIEVE)→RESPOND loop.
        Returns an AgentResult with the final output and the full trace.
        """
        trace: List[AgentStep] = []
        adjustments = 0
        mode = "balanced"

        if self.verbose:
            print("\n  " + "━" * 65)
            print("  VIBEFINDER AGENT — Reasoning Trace")
            print("  " + "━" * 65)

        # ── PLAN ──────────────────────────────────────────────────────────────
        step = self._log("PLAN", f"Analysing: {user_message!r:.60s}")
        trace.append(step)

        prefs = self.assistant.extract_preferences(user_message)

        step = self._log("PLAN", "Preferences extracted.", data={
            "genre":     prefs["genre"],
            "mood":      prefs["mood"],
            "energy":    f"{prefs['energy']:.2f}",
            "valence":   f"{prefs['valence']:.2f}",
            "tempo_bpm": prefs["tempo_bpm"],
        })
        trace.append(step)

        objectives = self._plan(prefs)
        if objectives:
            obj_desc = ", ".join(
                f"{k}={v}" for k, v in objectives.items() if not k.endswith("_label")
            )
            step = self._log("PLAN", f"Objectives set: {obj_desc}",
                             data={"energy_target": objectives.get("energy_label", "—")})
        else:
            step = self._log("PLAN", "No energy threshold needed — balanced retrieval.")
        trace.append(step)

        # ── RETRIEVE + CHECK loop ─────────────────────────────────────────────
        results = []
        passed  = False

        while not passed and adjustments <= _MAX_ADJUST_ITERATIONS:
            # RETRIEVE
            step = self._log(
                "RETRIEVE",
                f"Querying {len(self.assistant.songs)}-song catalog (mode={mode})…",
            )
            trace.append(step)

            results = self.assistant.retrieve(prefs, mode=mode)
            top_song  = results[0][0]
            top_score = results[0][1]

            step = self._log("RETRIEVE", f"Top result retrieved.", data={
                "song":   f"{top_song['title']} by {top_song['artist']}",
                "genre":  top_song["genre"],
                "mood":   top_song["mood"],
                "energy": f"{top_song['energy']:.2f}",
                "score":  f"{top_score:.2f}",
            })
            trace.append(step)

            # CHECK
            passed, reason = self._check(results[0], objectives)
            status = "PASS ✓" if passed else "FAIL ✗"
            step = self._log("CHECK", f"{status}  {reason}")
            trace.append(step)

            if not passed and adjustments < _MAX_ADJUST_ITERATIONS:
                # ADJUST
                new_mode = self._adjust_mode(mode, objectives)
                w_old    = SCORING_MODES[mode]
                w_new    = SCORING_MODES[new_mode]
                step = self._log("ADJUST", f"Switching mode: {mode} → {new_mode}", data={
                    "energy_weight": f"{w_old['energy']:.1f} → {w_new['energy']:.1f}",
                    "genre_weight":  f"{w_old['genre']:.1f}  → {w_new['genre']:.1f}",
                    "reason": "energy_focused mode raises energy weight 2.0→5.0",
                })
                trace.append(step)
                mode = new_mode
                adjustments += 1
            elif not passed:
                # exhausted iterations — accept and note the limitation
                step = self._log(
                    "ADJUST",
                    f"Max iterations ({_MAX_ADJUST_ITERATIONS}) reached. "
                    "Accepting best available result.",
                )
                trace.append(step)
                break

        # ── RESPOND ───────────────────────────────────────────────────────────
        step = self._log("RESPOND", "Generating personalised explanation…")
        trace.append(step)

        explanation = self.assistant.generate_explanation(user_message, prefs, results)

        if self.verbose:
            print("\n  " + "─" * 65)

        return AgentResult(
            prefs=prefs,
            final_mode=mode,
            recommendations=results,
            explanation=explanation,
            trace=trace,
            adjustments=adjustments,
            objectives_met=passed,
        )
