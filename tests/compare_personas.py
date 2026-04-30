"""
Fine-Tuning / Specialization — Few-Shot Persona Comparison.

Runs the same two queries through both the DEFAULT persona and the CRITIC
persona, then prints a side-by-side comparison with measurable vocabulary metrics.

The CRITIC persona is shaped by two few-shot examples embedded in its system
prompt (see ai_interface._CRITIC_FEW_SHOTS). The examples fix:
  - Sentence structure: observation → mechanism → functional use-case
  - Vocabulary:         production terms, sonic descriptors, BPM references
  - Tone:               analytical journalist, not friendly assistant

Metrics reported per response:
  word_count    total words
  music_terms   count of words from a production-vocabulary list
  term_density  music_terms / word_count  (higher = more specialized)
  specifics     count of song title / artist / BPM / energy value mentions

Run (from project root, with GEMINI_API_KEY set):
    python -m tests.compare_personas
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ai_interface import MusicAssistant

CATALOG_PATH = str(Path(__file__).parent.parent / "data" / "songs.csv")

# ── vocabulary lists ──────────────────────────────────────────────────────────

_MUSIC_TERMS = {
    # production
    "production", "mix", "mixing", "mastering", "compression", "compressed",
    "reverb", "delay", "distortion", "eq", "equalisation", "dynamic", "dynamics",
    "transient", "frequency", "frequencies", "waveform", "amplitude", "gain",
    "headroom", "saturation", "tape", "vinyl", "lo-fi", "lofi", "fidelity",
    # arrangement / texture
    "arrangement", "texture", "timbre", "harmonic", "harmony", "melody",
    "melodic", "chord", "rhythm", "rhythmic", "groove", "pulse", "tempo",
    "bpm", "bass", "bassline", "percussion", "drum", "synth", "synthesizer",
    "acoustic", "electronic", "instrumental", "vocal", "lyric",
    # sonic descriptors
    "warm", "bright", "dark", "muted", "crisp", "dense", "sparse",
    "atmospheric", "ambient", "spacious", "cinematic", "raw", "polished",
    # function
    "momentum", "intensity", "energy", "activation", "stimulus", "catharsis",
    "concentration", "focus", "sustained", "relentless", "forward",
}

_SPECIFICS_PATTERN = re.compile(
    r"\b(\d{2,3}\s*bpm|energy\s*[=:]\s*[\d.]+|energy\s+of\s+[\d.]+)\b",
    re.IGNORECASE,
)


# ── metrics ───────────────────────────────────────────────────────────────────

def _measure(text: str) -> dict:
    words  = re.findall(r"[a-z']+", text.lower())
    terms  = sum(1 for w in words if w in _MUSIC_TERMS)
    specifics = len(_SPECIFICS_PATTERN.findall(text))
    return {
        "word_count":   len(words),
        "music_terms":  terms,
        "term_density": f"{terms / max(len(words), 1):.1%}",
        "specifics":    specifics,
    }


def _bar(ratio: float, width: int = 20) -> str:
    filled = round(min(ratio, 1.0) * width)
    return "█" * filled + "░" * (width - filled)


# ── comparison runner ─────────────────────────────────────────────────────────

QUERIES = [
    "something chill for late-night studying, nothing too intense",
    "I need pump-up music for the gym, something with maximum energy",
]


def run_comparison():
    print("\n" + "═" * 70)
    print("  VIBEFINDER — FEW-SHOT PERSONA COMPARISON")
    print("  Measuring specialization: default assistant vs. music critic")
    print("═" * 70)

    default_assistant = MusicAssistant(CATALOG_PATH, style="default", use_context=False)
    critic_assistant  = MusicAssistant(CATALOG_PATH, style="critic",  use_context=False)

    all_default_density = []
    all_critic_density  = []

    for i, query in enumerate(QUERIES, 1):
        print(f"\n  ── Query {i}: {query!r}")
        print("  " + "─" * 66)

        # same prefs extraction (only needs one call)
        prefs = default_assistant.extract_preferences(query)
        recs  = default_assistant.retrieve(prefs)

        # generate explanations from both personas — same songs, same prefs
        default_exp = default_assistant.generate_explanation(query, prefs, recs, context_override="")
        critic_exp  = critic_assistant.generate_explanation(query, prefs, recs, context_override="")

        dm = _measure(default_exp)
        cm = _measure(critic_exp)

        all_default_density.append(float(dm["term_density"].rstrip("%")) / 100)
        all_critic_density.append(float(cm["term_density"].rstrip("%")) / 100)

        print(f"\n  DEFAULT PERSONA")
        print(f"  {default_exp}")
        print(f"\n  Metrics: {dm['word_count']} words | "
              f"{dm['music_terms']} music terms | "
              f"density {dm['term_density']} | "
              f"{dm['specifics']} numeric specifics")

        print(f"\n  CRITIC PERSONA  (few-shot shaped)")
        print(f"  {critic_exp}")
        print(f"\n  Metrics: {cm['word_count']} words | "
              f"{cm['music_terms']} music terms | "
              f"density {cm['term_density']} | "
              f"{cm['specifics']} numeric specifics")

        # delta
        word_delta  = cm["word_count"]  - dm["word_count"]
        term_delta  = cm["music_terms"] - dm["music_terms"]
        spec_delta  = cm["specifics"]   - dm["specifics"]
        print(f"\n  Δ  words={word_delta:+d}  music_terms={term_delta:+d}  "
              f"specifics={spec_delta:+d}")

    # aggregate summary
    avg_default = sum(all_default_density) / len(all_default_density)
    avg_critic  = sum(all_critic_density)  / len(all_critic_density)
    lift        = (avg_critic - avg_default) / max(avg_default, 0.001)

    print("\n" + "─" * 70)
    print("  AGGREGATE — MUSIC TERM DENSITY")
    print(f"  Default persona : {avg_default:.1%}  {_bar(avg_default * 4)}")
    print(f"  Critic persona  : {avg_critic:.1%}  {_bar(avg_critic  * 4)}")
    print(f"  Relative lift   : {lift:+.0%}")
    print()
    print("  INTERPRETATION")
    print("  Term density measures what fraction of all words are domain-specific")
    print("  music vocabulary. Higher density = more production-specific language.")
    print("  The few-shot examples embedded in _CRITIC_SYSTEM teach Claude to")
    print("  use terms like 'dynamic headroom', 'transient', and 'BPM' naturally,")
    print("  without being instructed to do so on each individual call.")
    print("═" * 70 + "\n")


if __name__ == "__main__":
    run_comparison()
