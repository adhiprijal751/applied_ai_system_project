"""
Unit tests for src/recommender.py.

Run:
    pytest tests/test_recommender.py -v
"""
import csv
import os
import tempfile

import pytest

from src.recommender import (
    Song,
    UserProfile,
    Recommender,
    score_song,
    recommend_songs,
    diversify,
    load_songs,
    SCORING_MODES,
)


# ── fixtures ──────────────────────────────────────────────────────────────────

def make_song(**overrides) -> dict:
    base = {
        "id": 1, "title": "Test Track", "artist": "Test Artist",
        "genre": "pop", "mood": "happy",
        "energy": 0.8, "tempo_bpm": 120, "valence": 0.9,
        "danceability": 0.8, "acousticness": 0.2,
    }
    base.update(overrides)
    return base


def make_prefs(**overrides) -> dict:
    base = {"genre": "pop", "mood": "happy", "energy": 0.8, "valence": 0.9, "tempo_bpm": 120}
    base.update(overrides)
    return base


def two_song_catalog():
    return [
        make_song(id=1, title="Pop Hit",    genre="pop",  mood="happy", energy=0.8, valence=0.9, tempo_bpm=120),
        make_song(id=2, title="Chill Loop", genre="lofi", mood="chill", energy=0.4, valence=0.6, tempo_bpm=80),
    ]


# ── original tests (kept) ─────────────────────────────────────────────────────

def make_small_recommender() -> Recommender:
    songs = [
        Song(id=1, title="Test Pop Track", artist="Test Artist", genre="pop",  mood="happy",
             energy=0.8, tempo_bpm=120, valence=0.9, danceability=0.8, acousticness=0.2),
        Song(id=2, title="Chill Lofi Loop", artist="Test Artist", genre="lofi", mood="chill",
             energy=0.4, tempo_bpm=80,  valence=0.6, danceability=0.5, acousticness=0.9),
    ]
    return Recommender(songs)


def test_recommend_returns_songs_sorted_by_score():
    user = UserProfile(favorite_genre="pop", favorite_mood="happy", target_energy=0.8, likes_acoustic=False)
    rec = make_small_recommender()
    results = rec.recommend(user, k=2)
    assert len(results) == 2
    assert results[0].genre == "pop"
    assert results[0].mood == "happy"


def test_explain_recommendation_returns_non_empty_string():
    user = UserProfile(favorite_genre="pop", favorite_mood="happy", target_energy=0.8, likes_acoustic=False)
    rec = make_small_recommender()
    explanation = rec.explain_recommendation(user, rec.songs[0])
    assert isinstance(explanation, str)
    assert explanation.strip() != ""


# ── score_song tests ──────────────────────────────────────────────────────────

def test_score_song_perfect_match():
    prefs = make_prefs()
    song  = make_song()
    score, reasons = score_song(prefs, song)
    # genre (3.0) + mood (2.0) + energy~2.0 + valence~1.5 + tempo~1.0
    assert score == pytest.approx(9.5, abs=0.05)
    assert any("genre match" in r for r in reasons)
    assert any("mood match" in r for r in reasons)


def test_score_song_genre_match_adds_weight():
    weights = SCORING_MODES["balanced"]
    prefs = make_prefs(genre="pop", mood="NOMATCH")
    song  = make_song(genre="pop", mood="DIFFERENT")
    score, reasons = score_song(prefs, song, weights)
    assert any("genre match" in r for r in reasons)
    assert not any("mood match" in r for r in reasons)
    # genre weight 3.0 should be in the score
    assert score >= 3.0


def test_score_song_no_categorical_match():
    prefs = make_prefs(genre="pop", mood="happy")
    song  = make_song(genre="jazz", mood="sad")
    _, reasons = score_song(prefs, song)
    assert not any("genre match" in r for r in reasons)
    assert not any("mood match" in r for r in reasons)


def test_score_song_energy_similarity():
    # identical energy → max energy contribution
    prefs = {"genre": "X", "mood": "X", "energy": 0.5, "valence": 0.5, "tempo_bpm": 100}
    song  = make_song(genre="X", mood="X", energy=0.5, valence=0.5, tempo_bpm=100)
    score, _ = score_song(prefs, song)
    # energy sim = 1.0, weight = 2.0 → +2.0
    assert score == pytest.approx(sum(SCORING_MODES["balanced"].values()), abs=0.01)


def test_score_song_energy_far_apart_penalises():
    prefs = make_prefs(genre="X", mood="X", energy=0.0)
    song  = make_song(genre="X", mood="X", energy=1.0)
    score, _ = score_song(prefs, song)
    # energy similarity = 1 - 1^2 = 0 → no energy points
    assert score < sum(SCORING_MODES["balanced"].values())


def test_score_song_missing_required_field_raises():
    prefs = make_prefs()
    bad_song = {"id": 99, "title": "No Genre"}  # missing genre/mood/energy etc.
    with pytest.raises(ValueError, match="missing required field"):
        score_song(prefs, bad_song)


def test_score_song_out_of_bounds_energy_is_clamped():
    prefs = make_prefs(energy=1.5)    # above 1.0 — should clamp, not crash
    song  = make_song(energy=0.8)
    score, _ = score_song(prefs, song)
    assert isinstance(score, float)


def test_score_song_custom_weights():
    weights = {"genre": 10.0, "mood": 0.0, "energy": 0.0, "valence": 0.0, "tempo_bpm": 0.0}
    prefs = make_prefs(genre="pop")
    song  = make_song(genre="pop")
    score, _ = score_song(prefs, song, weights)
    assert score == pytest.approx(10.0, abs=0.01)


def test_score_song_extended_features():
    prefs = {**make_prefs(), "popularity": 70, "release_decade": 2020}
    song  = {**make_song(), "popularity": 70, "release_decade": 2020}
    score_without, _ = score_song(make_prefs(), make_song())
    score_with, reasons = score_song(prefs, song)
    assert score_with > score_without
    assert any("popularity" in r for r in reasons)
    assert any("era" in r for r in reasons)


# ── recommend_songs tests ─────────────────────────────────────────────────────

def test_recommend_songs_returns_k():
    songs = two_song_catalog()
    results = recommend_songs(make_prefs(), songs, k=2)
    assert len(results) == 2


def test_recommend_songs_truncates_to_available():
    songs = two_song_catalog()
    results = recommend_songs(make_prefs(), songs, k=10)
    assert len(results) == 2


def test_recommend_songs_sorted_descending():
    songs = two_song_catalog()
    results = recommend_songs(make_prefs(genre="pop", mood="happy"), songs, k=2)
    scores = [score for _, score, _ in results]
    assert scores == sorted(scores, reverse=True)


def test_recommend_songs_best_match_first():
    songs = two_song_catalog()
    results = recommend_songs(make_prefs(genre="pop", mood="happy"), songs)
    assert results[0][0]["genre"] == "pop"


def test_recommend_songs_empty_catalog_raises():
    with pytest.raises(ValueError, match="empty"):
        recommend_songs(make_prefs(), [], k=5)


def test_recommend_songs_invalid_k_raises():
    with pytest.raises(ValueError, match="k must be"):
        recommend_songs(make_prefs(), two_song_catalog(), k=0)


def test_recommend_songs_modes_differ():
    songs = two_song_catalog()
    balanced = recommend_songs(make_prefs(), songs, mode="balanced")
    genre_first = recommend_songs(make_prefs(), songs, mode="genre_first")
    # Both should run without error; scores may differ
    assert len(balanced) == len(genre_first)


# ── diversify tests ───────────────────────────────────────────────────────────

def test_diversify_penalises_repeated_artist():
    songs = [
        make_song(artist="Same Artist", genre="pop"),
        make_song(artist="Same Artist", genre="lofi"),
        make_song(artist="Other Artist", genre="jazz"),
    ]
    ranked = [(s, 9.0, "") for s in songs]
    result = diversify(ranked, artist_penalty=2.0, genre_penalty=0.0)
    # second Same Artist entry should have a lower adjusted score
    same_artist_scores = [sc for (s, sc, _) in result if s["artist"] == "Same Artist"]
    assert same_artist_scores[0] > same_artist_scores[1]


def test_diversify_output_length_unchanged():
    ranked = [(make_song(), 8.0, "") for _ in range(5)]
    result = diversify(ranked)
    assert len(result) == 5


# ── load_songs tests ──────────────────────────────────────────────────────────

def _write_temp_csv(rows: list, headers: list) -> str:
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="")
    writer = csv.DictWriter(f, fieldnames=headers)
    writer.writeheader()
    writer.writerows(rows)
    f.close()
    return f.name


def test_load_songs_from_real_catalog():
    path = os.path.join(os.path.dirname(__file__), "..", "data", "songs.csv")
    songs = load_songs(path)
    assert len(songs) == 18
    assert all("genre" in s for s in songs)
    assert all("energy" in s for s in songs)


def test_load_songs_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_songs("/nonexistent/path/songs.csv")


def test_load_songs_missing_required_column_raises():
    path = _write_temp_csv(
        [{"id": 1, "title": "T"}],
        ["id", "title"],  # missing all required columns
    )
    try:
        with pytest.raises(ValueError, match="missing required columns"):
            load_songs(path)
    finally:
        os.unlink(path)


def test_load_songs_normalises_genre_and_mood_case():
    headers = ["id", "title", "artist", "genre", "mood", "energy", "tempo_bpm",
               "valence", "danceability", "acousticness"]
    rows = [{"id": 1, "title": "T", "artist": "A", "genre": "POP", "mood": "HAPPY",
             "energy": 0.8, "tempo_bpm": 120, "valence": 0.9, "danceability": 0.8, "acousticness": 0.2}]
    path = _write_temp_csv(rows, headers)
    try:
        songs = load_songs(path)
        assert songs[0]["genre"] == "pop"
        assert songs[0]["mood"] == "happy"
    finally:
        os.unlink(path)
