"""
RAG-powered music recommendation interface — powered by Groq (Llama 3.3).

Pipeline (default, single-source):
  1. User types a natural-language request.
  2. Llama 3.3 extracts structured listening preferences (genre, mood, energy …).
  3. The existing recommender retrieves the top-5 matching songs from the catalog.
  4. Llama 3.3 synthesises a personalised explanation of the picks.

RAG Enhancement (multi-source, use_context=True):
  Same pipeline, but step 4 also receives relevant chunks from
  docs/catalog_context.md — genre profiles, mood descriptions, and
  listening-scenario guides.

Fine-Tuning / Specialization (style="critic"):
  Swaps the default system prompt for a few-shot music-critic persona.

Set GROQ_API_KEY in your .env file before running.
Get a free key at: https://console.groq.com → "API Keys"
"""

import json
import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from groq import Groq
from dotenv import load_dotenv

from recommender import load_songs, recommend_songs

load_dotenv()

logger = logging.getLogger(__name__)

_MODEL = "llama-3.3-70b-versatile"   # free tier: 30 req/min, 500 req/day

_CATALOG_GENRES = "pop, lofi, rock, ambient, jazz, synthwave, edm, country, classical, hip-hop, metal, r&b, folk, indie pop, blues"
_CATALOG_MOODS  = "happy, chill, intense, relaxed, focused, moody, energetic, peaceful, sad, aggressive, romantic, nostalgic"

# ── System prompts ────────────────────────────────────────────────────────────

_BASE_SYSTEM = f"""You are VibeFinder, an AI music recommendation assistant.
Your catalog contains songs across these genres: {_CATALOG_GENRES}.
Available moods: {_CATALOG_MOODS}.

When asked to extract preferences, respond with ONLY a valid JSON object — no prose, no markdown fences.
Required keys:
  "genre"     (string — pick the closest catalog genre)
  "mood"      (string — pick the closest catalog mood)
  "energy"    (float 0.0-1.0 — 0=very calm, 1=very intense)
  "valence"   (float 0.0-1.0 — 0=dark/melancholic, 1=bright/joyful)
  "tempo_bpm" (integer 60-180)

When asked to explain recommendations, write 2-3 warm, conversational sentences.
Call out 1-2 specific songs by name and say why they suit the request. Be concise.
"""

_CRITIC_FEW_SHOTS = """
## Writing style guide - few-shot examples

Example 1
User request: "something chill for late-night studying"
Top song: Midnight Coding by LoRoom (lofi, chill, energy=0.42, 78 BPM)
Expected response:
LoRoom's Midnight Coding earns its place here through restraint - the deliberately
compressed, tape-warmed production sits in the background rather than competing for
attention, which is exactly what sustained concentration requires. At 78 BPM its pulse
is steady enough to anchor focus without becoming rhythmically interesting. This is
lo-fi doing what the genre does best: disappearing into the room.

Example 2
User request: "pump-up music for the gym, something relentless"
Top song: Bass Drop Zero by Circuit Rush (edm, energetic, energy=0.95, 140 BPM)
Expected response:
Circuit Rush's Bass Drop Zero operates at the extreme end of the intensity spectrum -
at 0.95 energy there is almost no dynamic headroom left, which translates to a
relentless forward momentum that works exceptionally well under physical duress. The
140 BPM tempo sits in the optimal range for high-intensity interval training: fast
enough to drive pace without becoming rhythmically chaotic. This is production
engineered to override hesitation.

## Your task
Apply this writing style - specific production observations, functional context,
mechanism-then-use-case sentence structure - to the recommendations you are given.
Two to three sentences maximum. Do not summarise the score numbers.
"""

_CRITIC_SYSTEM = _BASE_SYSTEM + _CRITIC_FEW_SHOTS

# ── Context retrieval from catalog_context.md ─────────────────────────────────

_CONTEXT_DOC_PATH = Path(__file__).parent.parent / "docs" / "catalog_context.md"


def _load_context_chunks(genre: str, mood: str) -> str:
    """
    RAG Enhancement - second data source.
    Extracts the genre and mood sections from catalog_context.md.
    """
    if not _CONTEXT_DOC_PATH.exists():
        logger.warning("catalog_context.md not found; skipping context enrichment.")
        return ""

    text = _CONTEXT_DOC_PATH.read_text(encoding="utf-8")

    sections: Dict[str, str] = {}
    current_key = None
    buffer: List[str] = []
    for line in text.splitlines():
        if line.startswith("### "):
            if current_key:
                sections[current_key] = "\n".join(buffer).strip()
            current_key = line[4:].strip().lower()
            buffer = []
        else:
            buffer.append(line)
    if current_key:
        sections[current_key] = "\n".join(buffer).strip()

    scenario_match = re.search(r"## Listening Scenario Guide\n([\s\S]+?)(?=\n##|\Z)", text)
    scenario_text  = scenario_match.group(1).strip() if scenario_match else ""

    chunks: List[str] = []
    if genre in sections:
        chunks.append(f"Genre context - {genre}:\n{sections[genre]}")
    if mood in sections:
        chunks.append(f"Mood context - {mood}:\n{sections[mood]}")
    if scenario_text:
        chunks.append(f"Listening scenarios:\n{scenario_text}")

    logger.debug("Context retrieved for genre='%s', mood='%s'", genre, mood)
    return "\n\n".join(chunks)


# ── Main assistant class ──────────────────────────────────────────────────────

class MusicAssistant:
    """
    RAG pipeline: natural-language -> structured prefs -> song retrieval -> LLM explanation.

    Parameters
    ----------
    catalog_path : str   Path to songs.csv.
    style        : str   "default" or "critic".
    use_context  : bool  Inject catalog_context.md chunks into explanation prompt.
    """

    def __init__(self, catalog_path: str, style: str = "default", use_context: bool = True):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY is not set.\n"
                "  1. Go to https://console.groq.com\n"
                "  2. Sign in → API Keys → Create API key\n"
                "  3. Paste it into your .env file as: GROQ_API_KEY=your-key-here"
            )
        self.client      = Groq(api_key=api_key)
        self.songs       = load_songs(catalog_path)
        self.style       = style
        self.use_context = use_context
        self._system     = _CRITIC_SYSTEM if style == "critic" else _BASE_SYSTEM
        logger.info("MusicAssistant ready - %d songs, style=%s, context=%s, model=%s",
                    len(self.songs), style, use_context, _MODEL)

    def _call(self, prompt: str, max_tokens: int = 512) -> str:
        """Single Groq API call with the configured system prompt."""
        response = self.client.chat.completions.create(
            model=_MODEL,
            messages=[
                {"role": "system", "content": self._system},
                {"role": "user",   "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()

    # ── RAG step 1: extract structured preferences ────────────────────────────

    def extract_preferences(self, user_message: str) -> Dict:
        """Call the LLM to turn a free-text request into a structured prefs dict."""
        logger.debug("Extracting preferences from: %r", user_message[:120])

        raw = self._call(
            "Extract music preferences from this request as JSON only:\n\n" + user_message,
            max_tokens=256,
        )

        # strip accidental markdown fences
        if raw.startswith("```"):
            raw = raw.split("```")[1].lstrip("json").strip()

        try:
            prefs = json.loads(raw)
        except json.JSONDecodeError as exc:
            logger.error("LLM returned non-JSON: %s", raw)
            raise ValueError("Could not parse preferences from LLM response.") from exc

        prefs["genre"]     = str(prefs.get("genre", "pop")).strip().lower()
        prefs["mood"]      = str(prefs.get("mood",  "chill")).strip().lower()
        prefs["energy"]    = max(0.0, min(1.0, float(prefs.get("energy",   0.5))))
        prefs["valence"]   = max(0.0, min(1.0, float(prefs.get("valence",  0.5))))
        prefs["tempo_bpm"] = max(60,  min(180,  int(prefs.get("tempo_bpm", 100))))

        logger.info("Extracted prefs: %s", prefs)
        return prefs

    # ── RAG step 2: retrieve songs (source 1 - songs.csv) ────────────────────

    def retrieve(self, prefs: Dict, k: int = 5, mode: str = "balanced") -> List[Tuple]:
        """Use the existing weighted recommender to fetch top-k songs."""
        results = recommend_songs(prefs, self.songs, k=k, mode=mode)
        logger.info("Retrieved %d songs (mode=%s)", len(results), mode)
        return results

    # ── RAG step 3: generate explanation ─────────────────────────────────────

    def generate_explanation(
        self,
        user_message: str,
        prefs: Dict,
        recommendations: List[Tuple],
        context_override: Optional[str] = None,
    ) -> str:
        """Ask the LLM to explain the recommendations, optionally with doc context."""
        rec_lines = "\n".join(
            f"{i+1}. {song['title']} by {song['artist']} "
            f"({song['genre']}, {song['mood']}, energy={song['energy']}) - score {score:.2f}"
            for i, (song, score, _) in enumerate(recommendations)
        )
        prefs_summary = (
            f"genre={prefs['genre']}, mood={prefs['mood']}, "
            f"energy={prefs['energy']:.2f}, valence={prefs['valence']:.2f}, "
            f"tempo={prefs['tempo_bpm']} bpm"
        )

        if context_override is not None:
            context_block = context_override
        elif self.use_context:
            context_block = _load_context_chunks(prefs["genre"], prefs["mood"])
        else:
            context_block = ""

        context_section = (
            f"\nBackground knowledge (retrieved from catalog context):\n{context_block}\n"
            if context_block else ""
        )

        prompt = (
            f"The user asked: '{user_message}'\n"
            f"Extracted preferences: {prefs_summary}\n"
            f"{context_section}\n"
            f"Retrieved songs:\n{rec_lines}\n\n"
            "Write a 2-3 sentence explanation of why these songs match the request."
        )

        explanation = self._call(prompt, max_tokens=512)
        logger.debug("Generated explanation (%d chars, style=%s)", len(explanation), self.style)
        return explanation

    # ── public entry point ────────────────────────────────────────────────────

    def chat(self, user_message: str, mode: str = "balanced") -> Tuple[Dict, List, str]:
        """Full RAG pipeline. Returns (prefs, recommendations, explanation)."""
        if not user_message.strip():
            raise ValueError("User message is empty.")
        logger.info("chat() - %r (style=%s, context=%s)", user_message[:80], self.style, self.use_context)
        prefs           = self.extract_preferences(user_message)
        recommendations = self.retrieve(prefs, mode=mode)
        explanation     = self.generate_explanation(user_message, prefs, recommendations)
        return prefs, recommendations, explanation
