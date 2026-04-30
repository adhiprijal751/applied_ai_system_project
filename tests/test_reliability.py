"""
Reliability tests for the VibeFinder recommender.

These verify system-level properties rather than individual functions:
  - Determinism: same input always produces the same output
  - Monotonicity: a better-matching song always scores higher
  - Boundary conditions: k=1, k=len(songs), k > len(songs)
  - Mode consistency: different scoring modes always return valid results

Run:
    pytest tests/test_reliability.py -v
"""
import os

import pytest

from src.recommender import load_songs, recommend_songs, score_song, diversify, SCORING_MODES


# ── shared catalog fixture ─────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def catalog():
    path = os.path.join(os.path.dirname(__file__), "..", "data", "songs.csv")
    return load_songs(path)


@pytest.fixture(scope="module")
def base_prefs():
    return {"genre": "lofi", "mood": "chill", "energy": 0.38, "valence": 0.58, "tempo_bpm": 76}


# ── determinism ───────────────────────────────────────────────────────────────

def test_same_input_same_output(catalog, base_prefs):
    """Recommender is deterministic — identical inputs produce identical outputs."""
    run1 = recommend_songs(base_prefs, catalog, k=5)
    run2 = recommend_songs(base_prefs, catalog, k=5)
    assert [(s["id"], sc) for s, sc, _ in run1] == [(s["id"], sc) for s, sc, _ in run2]


def test_score_song_deterministic(catalog, base_prefs):
    for song in catalog[:5]:
        s1, _ = score_song(base_prefs, song)
        s2, _ = score_song(base_prefs, song)
        assert s1 == s2


# ── monotonicity ──────────────────────────────────────────────────────────────

def test_perfect_genre_mood_match_beats_partial(catalog):
    """A song matching both genre and mood must outscore one matching neither."""
    weights = SCORING_MODES["balanced"]
    prefs = {"genre": "lofi", "mood": "chill", "energy": 0.4, "valence": 0.6, "tempo_bpm": 80}

    lofi_chill = next(s for s in catalog if s["genre"] == "lofi" and s["mood"] == "chill")
    no_match   = next(s for s in catalog if s["genre"] == "metal")

    score_match, _ = score_song(prefs, lofi_chill, weights)
    score_no,    _ = score_song(prefs, no_match,   weights)
    assert score_match > score_no


def test_results_in_descending_score_order(catalog, base_prefs):
    results = recommend_songs(base_prefs, catalog, k=10)
    scores = [sc for _, sc, _ in results]
    assert scores == sorted(scores, reverse=True)


# ── boundary conditions ───────────────────────────────────────────────────────

def test_k_equals_1(catalog, base_prefs):
    results = recommend_songs(base_prefs, catalog, k=1)
    assert len(results) == 1


def test_k_equals_catalog_length(catalog, base_prefs):
    results = recommend_songs(base_prefs, catalog, k=len(catalog))
    assert len(results) == len(catalog)


def test_k_larger_than_catalog(catalog, base_prefs):
    """Asking for more songs than exist should return all songs, not crash."""
    results = recommend_songs(base_prefs, catalog, k=9999)
    assert len(results) == len(catalog)


def test_all_scoring_modes_return_results(catalog, base_prefs):
    for mode in SCORING_MODES:
        results = recommend_songs(base_prefs, catalog, k=5, mode=mode)
        assert len(results) == 5, f"Mode '{mode}' returned fewer than 5 results"


def test_all_scoring_modes_produce_valid_scores(catalog, base_prefs):
    for mode in SCORING_MODES:
        results = recommend_songs(base_prefs, catalog, k=5, mode=mode)
        for _, score, explanation in results:
            assert score >= 0, f"Negative score in mode '{mode}'"
            assert isinstance(explanation, str)


# ── diversify reliability ──────────────────────────────────────────────────────

def test_diversify_never_increases_score(catalog, base_prefs):
    """Diversity re-ranking should only reduce or preserve scores, never inflate them."""
    full = recommend_songs(base_prefs, catalog, k=len(catalog))
    original_top_score = full[0][1]
    diversified = diversify(full)
    div_top_score = diversified[0][1]
    assert div_top_score <= original_top_score + 1e-9


def test_diversify_output_has_all_songs(catalog, base_prefs):
    full = recommend_songs(base_prefs, catalog, k=len(catalog))
    diversified = diversify(full)
    assert len(diversified) == len(full)


# ── score validity ────────────────────────────────────────────────────────────

def test_scores_non_negative_across_catalog(catalog):
    prefs = {"genre": "reggae", "mood": "vibes", "energy": 0.5, "valence": 0.5, "tempo_bpm": 100}
    for song in catalog:
        score, _ = score_song(prefs, song)
        assert score >= 0, f"Negative score for song '{song['title']}'"


def test_score_without_categorical_match_still_positive(catalog):
    """Even a zero-category-match should earn positive numeric feature points."""
    prefs = {"genre": "NOMATCH", "mood": "NOMATCH", "energy": 0.5, "valence": 0.5, "tempo_bpm": 100}
    for song in catalog:
        score, _ = score_song(prefs, song)
        assert score > 0, f"Expected positive numeric score for '{song['title']}'"
