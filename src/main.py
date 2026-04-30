"""
VibeFinder — Music Recommender entry point.

Demo mode (default):
    python -m src.main

AI chat mode (requires GEMINI_API_KEY):
    python -m src.main --chat
"""

import argparse
import logging
import sys
from pathlib import Path

# ── project root so 'data/' and 'logs/' resolve correctly regardless of CWD ──
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))

from recommender import load_songs, recommend_songs, diversify, SCORING_MODES


# ── logging setup ─────────────────────────────────────────────────────────────

def _setup_logging() -> None:
    log_dir = _ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / "app.log"

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    # file: full debug trace
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-8s  %(name)s  %(message)s"))
    root.addHandler(fh)

    # console: warnings and above only (keeps CLI output clean)
    ch = logging.StreamHandler()
    ch.setLevel(logging.WARNING)
    ch.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    root.addHandler(ch)


logger = logging.getLogger(__name__)


# ── table formatter ───────────────────────────────────────────────────────────

try:
    from tabulate import tabulate
    _TABULATE = True
except ImportError:
    _TABULATE = False


def _truncate(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


def print_table(recs: list, max_score: float) -> None:
    rows = []
    for rank, (song, score, explanation) in enumerate(recs, start=1):
        rows.append([
            f"#{rank}",
            _truncate(song["title"],  24),
            _truncate(song["artist"], 18),
            song["genre"],
            f"{score:.2f}/{max_score:.1f}",
            _truncate(explanation, 60),
        ])
    headers = ["#", "Title", "Artist", "Genre", "Score", "Reasons"]
    if _TABULATE:
        print(tabulate(rows, headers=headers, tablefmt="rounded_outline"))
    else:
        col_w = [4, 26, 20, 12, 11, 62]
        sep = "  ".join("-" * w for w in col_w)
        print("  ".join(h.ljust(w) for h, w in zip(headers, col_w)))
        print(sep)
        for row in rows:
            print("  ".join(str(v).ljust(w) for v, w in zip(row, col_w)))
    print()


def section(title: str) -> None:
    print(f"\n{'━'*75}")
    print(f"  {title}")
    print(f"{'━'*75}\n")


def run_profile(label: str, prefs: dict, songs: list, mode: str = "balanced",
                use_diversity: bool = False, weights: dict = None) -> None:
    recs = recommend_songs(prefs, songs, k=5, mode=mode, weights=weights)
    if use_diversity:
        full = recommend_songs(prefs, songs, k=len(songs), mode=mode, weights=weights)
        recs = diversify(full)[:5]

    resolved = weights if weights is not None else SCORING_MODES.get(mode, SCORING_MODES["balanced"])
    max_score = sum(resolved.values())
    for key in ("popularity", "release_decade", "instrumentalness", "loudness", "explicit_mood_tags"):
        if key in prefs:
            max_score += resolved.get(key, {"popularity": 0.5, "release_decade": 1.0,
                                            "instrumentalness": 1.0, "loudness": 1.0,
                                            "explicit_mood_tags": 2.0}[key])

    diversity_tag = " + DIVERSITY PENALTY" if use_diversity else ""
    print(f"  Profile : {label}")
    print(f"  Mode    : [{mode.upper()}]{diversity_tag}")
    print(f"  Prefs   : {', '.join(f'{k}={v}' for k, v in prefs.items())}\n")
    print_table(recs, max_score)
    logger.info("Profile '%s' (%s) completed.", label, mode)


# ── predefined demo profiles ──────────────────────────────────────────────────

CHILL_LOFI = {
    "genre": "lofi", "mood": "chill",
    "energy": 0.38,  "valence": 0.58, "tempo_bpm": 76,
}
HIGH_ENERGY_POP = {
    "genre": "pop",  "mood": "happy",
    "energy": 0.85,  "valence": 0.82, "tempo_bpm": 125,
}
INTENSE_ROCK = {
    "genre": "rock", "mood": "intense",
    "energy": 0.91,  "valence": 0.45, "tempo_bpm": 150,
}
NOSTALGIC_ACOUSTIC = {
    "genre": "folk",   "mood": "nostalgic",
    "energy": 0.35,    "valence": 0.65,  "tempo_bpm": 95,
    "popularity":       50,
    "release_decade":   2010,
    "instrumentalness": 0.40,
    "loudness":         0.45,
    "explicit_mood_tags": {"nostalgic", "warm", "bittersweet"},
}


# ── demo mode ─────────────────────────────────────────────────────────────────

def run_demo(songs: list) -> None:
    section("CHALLENGE 2 — Scoring Modes: same profile, four different lenses")
    for mode in SCORING_MODES:
        run_profile("Chill Lofi Studier", CHILL_LOFI, songs, mode=mode)

    section("CHALLENGE 3 — Diversity Penalty: before vs. after")
    print("  WITHOUT diversity penalty:\n")
    run_profile("Chill Lofi Studier", CHILL_LOFI, songs, mode="balanced")
    print("  WITH diversity penalty (artist_penalty=1.5, genre_penalty=0.75):\n")
    run_profile("Chill Lofi Studier", CHILL_LOFI, songs, mode="balanced", use_diversity=True)

    section("CHALLENGE 1 — Extended Features: popularity · era · instrumentalness · loudness · tags")
    run_profile("Nostalgic Acoustic (extended)", NOSTALGIC_ACOUSTIC, songs, mode="balanced")

    section("REFERENCE — Standard Profiles (balanced mode)")
    run_profile("High-Energy Pop Fan", HIGH_ENERGY_POP, songs)
    run_profile("Deep Intense Rock",   INTENSE_ROCK,    songs)


# ── chat mode (RAG, multi-source) ────────────────────────────────────────────

def run_chat(catalog_path: str, style: str = "default") -> None:
    try:
        from ai_interface import MusicAssistant
    except ImportError as exc:
        print(f"ERROR: Could not import ai_interface — {exc}")
        sys.exit(1)

    try:
        assistant = MusicAssistant(catalog_path, style=style, use_context=True)
    except EnvironmentError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

    style_label = "Music Critic" if style == "critic" else "AI Music Assistant"
    print(f"\n╔══════════════════════════════════════════╗")
    print(f"║   VibeFinder — {style_label:<25s}║")
    print(f"╚══════════════════════════════════════════╝")
    if style == "critic":
        print("  Style: few-shot music-critic persona")
    print("  Context: genre & mood knowledge base enabled (multi-source RAG)")
    print("  Type 'quit' to exit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        try:
            prefs, recs, explanation = assistant.chat(user_input)
            print(f"\nExtracted: genre={prefs['genre']}, mood={prefs['mood']}, "
                  f"energy={prefs['energy']:.2f}, tempo={prefs['tempo_bpm']} bpm\n")
            print_table(recs, max_score=9.5)
            print(f"VibeFinder: {explanation}\n")
        except ValueError as exc:
            print(f"Could not process request: {exc}\n")
        except Exception as exc:
            logger.error("Unexpected error in chat loop: %s", exc, exc_info=True)
            print(f"Unexpected error: {exc}\n")


# ── agent mode (agentic workflow) ─────────────────────────────────────────────

def run_agent(catalog_path: str, style: str = "default") -> None:
    try:
        from agent import VibefinderAgent
    except ImportError as exc:
        print(f"ERROR: Could not import agent — {exc}")
        sys.exit(1)

    try:
        agent = VibefinderAgent(catalog_path, style=style, verbose=True)
    except EnvironmentError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

    print("\n╔══════════════════════════════════════════╗")
    print("║   VibeFinder — Agentic Mode              ║")
    print("╚══════════════════════════════════════════╝")
    print("  Each request runs a PLAN→RETRIEVE→CHECK→ADJUST→RESPOND loop.")
    print("  Intermediate steps are printed so you can follow the reasoning.")
    print("  Type 'quit' to exit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        try:
            result = agent.run(user_input)
            print_table(result.recommendations, max_score=9.5)
            print(f"VibeFinder [{result.final_mode} mode"
                  f"{', adjusted' if result.adjustments else ''}]: "
                  f"{result.explanation}\n")
            if not result.objectives_met:
                print("  Note: energy objective was not fully satisfied after "
                      f"{result.adjustments} adjustment(s). "
                      "See trace above for details.\n")
        except ValueError as exc:
            print(f"Could not process request: {exc}\n")
        except Exception as exc:
            logger.error("Unexpected error in agent loop: %s", exc, exc_info=True)
            print(f"Unexpected error: {exc}\n")


# ── entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    _setup_logging()
    logger.info("VibeFinder starting.")

    parser = argparse.ArgumentParser(
        description="VibeFinder Music Recommender",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Modes:\n"
            "  (default)      Demo — hardcoded profiles, no API key\n"
            "  --chat         RAG chat — natural language, multi-source context\n"
            "  --agent        Agentic — PLAN/CHECK/ADJUST reasoning trace\n\n"
            "Style (--chat and --agent only):\n"
            "  --style default   Warm conversational assistant (default)\n"
            "  --style critic    Few-shot music-journalist persona\n"
        ),
    )
    parser.add_argument("--chat",  action="store_true",
                        help="Interactive RAG chat mode (requires GEMINI_API_KEY).")
    parser.add_argument("--agent", action="store_true",
                        help="Agentic mode with observable reasoning trace.")
    parser.add_argument("--style", choices=["default", "critic"], default="default",
                        help="Response persona: 'default' (friendly) or 'critic' (few-shot journalist).")
    args = parser.parse_args()

    catalog_path = str(_ROOT / "data" / "songs.csv")

    try:
        if args.agent:
            run_agent(catalog_path, style=args.style)
        elif args.chat:
            run_chat(catalog_path, style=args.style)
        else:
            songs = load_songs(catalog_path)
            print(f"\nLoaded {len(songs)} songs from catalog.")
            run_demo(songs)
    except FileNotFoundError as exc:
        logger.error("Catalog file not found: %s", exc)
        print(f"ERROR: {exc}")
        sys.exit(1)
    except Exception as exc:
        logger.exception("Fatal error: %s", exc)
        print(f"Fatal error — see logs/app.log for details.\n{exc}")
        sys.exit(1)

    logger.info("VibeFinder finished successfully.")


if __name__ == "__main__":
    main()
