# VibeFinder Catalog Context — Knowledge Base

This document is the second retrieval source in the RAG pipeline.
It provides genre profiles, mood profiles, and listening-scenario guides
that Claude uses to enrich recommendation explanations beyond raw score data.

---

## Genre Profiles

### lofi
Lo-fi (low fidelity) music is defined by intentionally imperfect audio — tape hiss,
vinyl crackle, pitch drift, muffled high-end — that creates warmth and nostalgia rather
than pristine clarity. Born in 1990s bedroom studios, it evolved into a genre built around
sampled jazz chords, slow hip-hop drum patterns, and ambient nature sounds. Typical energy:
0.25–0.55. Tempo: 60–90 BPM. The low dynamic range means it never demands attention, which
makes it uniquely suited to tasks requiring sustained background concentration.

### pop
Contemporary pop prioritises melodic accessibility, tight production, and emotional
immediacy. High-energy pop (0.75–0.95) is built for immediate impact — compressed, bright,
and metrically rigid. Tempo typically 100–130 BPM. The genre's strength is broad emotional
legibility; its weakness is that it rarely sustains complexity over repeated listening.

### rock
Guitar-driven arrangements with rhythmic tension as the primary engine. High-energy rock
(0.85–0.97) in the catalog represents modern alternative and hard rock — distorted guitars,
driving percussion, tempo 140–170 BPM. Produces adrenaline response through dynamic contrast
and aggressive transients. Best when the listener needs to push through resistance.

### ambient
Ambient music removes rhythmic expectation entirely, prioritising texture and space over
pulse. Very low energy (0.20–0.35), slow or no tempo. Designed to blend with the environment
rather than direct it. The original "furniture music" of Erik Satie — present but unobtrusive.

### jazz
Jazz in this catalog represents modern café jazz — acoustic piano, upright bass, brushed
drums. Mid-tempo (85–100 BPM), moderate energy (0.35–0.50). The harmonic complexity rewards
repeated listening without demanding active engagement. Works well when the listener wants
warmth without passivity.

### synthwave
Retro-electronic genre built around 1980s synthesizer aesthetics — analog arpeggios,
gated reverb drums, neon nostalgia. Energy 0.70–0.80, tempo 100–120 BPM. Creates a
cinematic, slightly melancholic mood even at high energy. Best described as driving at night
with nowhere specific to be.

### edm
Electronic Dance Music maximises physical response — high BPM (130–150), near-maximum
energy (0.90–0.98), heavy low-frequency content. Designed for continuous movement. Lacks
dynamic variation by design; the relentlessness is the point.

### hip-hop
Hip-hop in this catalog occupies the focused mid-range — boom-bap influenced production,
moderate tempo (88–96 BPM), energy 0.60–0.75. Lyric-forward but instrumental enough for
concentration. Best when the listener wants rhythm without surrendering cognitive bandwidth.

### blues
Blues carries emotional weight through simplicity — 12-bar structures, expressive guitar,
sparse arrangement. Low-to-mid energy (0.40–0.55). The genre is architecturally built around
tension and release, which creates a paradoxical sense of resolution in sadness. Best when
the listener needs to sit with a feeling rather than escape it.

### classical
Classical (in catalog: solo strings/piano) requires the highest listener openness but
rewards it with the most dynamic range. Very low energy (0.15–0.30), tempo 60–70 BPM.
Evidence-based for improving sustained attention and reducing cortisol. Best for deep work
or emotional decompression.

### folk
Folk music's acoustic rootedness creates warmth and intimacy. Moderate energy (0.25–0.50),
tempo 80–110 BPM, high acousticness. The genre's storytelling tradition gives it an emotional
specificity that abstract electronic music cannot replicate. Best when the listener wants to
feel something specific rather than something general.

### metal
Extreme energy (0.95–0.99), aggressive mood, very high tempo (160–180 BPM). Metal works
through controlled aggression — the technicality and precision underneath the volume reward
close listening. Best for high-intensity physical output or emotional catharsis.

### r&b
Rhythm and blues prioritises groove and emotional intimacy. Mid-tempo (80–95 BPM), energy
0.50–0.65. Vocal-forward, warm production. Best when the listener wants connection rather
than stimulation.

### indie pop
Indie pop blends pop accessibility with lo-fi texture and emotional earnestness. Energy
0.70–0.85, tempo 115–130 BPM. Less compressed than mainstream pop, more melodically
idiosyncratic. Best when the listener wants uplift that doesn't feel corporate.

### country
Country in this catalog represents contemporary singer-songwriter country — acoustic
instrumentation, mid-tempo (90–100 BPM), warm valence (0.70–0.80). Nostalgic and
narrative-driven. Best for unwinding with a sense of place.

---

## Mood Profiles

### chill
Relaxed and ambient without melancholy — the listener is at rest, not processing
something difficult. Low stimulus, mid-to-high valence (0.55–0.75). Best context: studying,
reading, unwinding after high-stress periods. Distinguished from "relaxed" mainly by a
slightly more active sonic texture.

### focused
The listener is working. Slightly higher energy than chill (0.35–0.65), minimal melodic
variation to avoid pulling attention. Instrumental tracks score best here. The key
requirement is rhythmic consistency without rhythmic interest — a steady pulse the brain
can ignore.

### happy
High valence (0.75–0.90), upbeat energy. The listener wants to feel good, not think hard.
Best when context is social, recreational, or transitional (commute, exercise warm-up).

### intense
Emotional and sonic intensity together — driving energy, lower valence, purposeful
forward motion. Best for physical exertion or tasks requiring sustained effort against
resistance.

### nostalgic
A backward-looking emotional state — warm, slightly bittersweet, seeking connection to
something past. Mid-low energy (0.30–0.55), moderate valence (0.60–0.75). Works through
texture and timbre rather than energy.

### moody
Ambiguous emotional state — neither clearly positive nor clearly negative. Often described
as cinematic or atmospheric. Best when the listener's internal state is complex and music
should reflect rather than resolve that complexity.

### sad
The listener is in or seeking emotional catharsis. Low valence (0.20–0.40), low-to-mid
energy. The blues genre is architecturally suited to this mood because its structure models
feeling and resolution simultaneously.

### peaceful
The quietest emotional state in the catalog — associated with classical and ambient music.
Very low energy, high acousticness, minimal percussion. Best for meditation, sleep, or
post-exercise recovery.

### romantic
Warm, intimate, emotionally open. Mid-energy (0.50–0.65), high valence. R&B and certain
jazz tracks serve this mood best through vocal presence and harmonic richness.

### relaxed
Close to chill but with slightly more passive energy — the listener is unwinding rather
than maintaining ambient focus. Country and jazz serve this mood well with their acoustic
warmth and unhurried tempos.

### energetic
The listener wants physical and emotional activation. High energy (0.85–0.98), high tempo.
EDM is the clearest match. Distinguished from "intense" by valence — energetic is positive,
intense is neutral or negative.

### aggressive
Highest-stimulus category — metal and hard rock. The listener actively wants confrontation
or emotional catharsis through volume and speed.

---

## Listening Scenario Guide

| Scenario | Best Genre | Best Mood | Energy | Tempo (BPM) |
|---|---|---|---|---|
| Late-night studying | lofi | chill, focused | 0.25–0.45 | 60–85 |
| Deep focus / flow state | lofi, ambient, classical | focused, peaceful | 0.20–0.50 | 60–90 |
| High-intensity workout | edm, metal, rock | energetic, aggressive | 0.85–1.0 | 130–170 |
| Moderate workout / run | pop, hip-hop | intense, energetic | 0.70–0.88 | 120–140 |
| Morning commute | pop, indie pop | happy, energetic | 0.65–0.85 | 110–130 |
| Background at a café | jazz, country | relaxed, chill | 0.30–0.55 | 80–100 |
| Emotional processing | blues, folk, r&b | sad, nostalgic, romantic | 0.30–0.60 | 80–105 |
| Night drive / winding down | synthwave, ambient | moody, chill | 0.45–0.75 | 95–115 |
| Social gathering | pop, indie pop | happy, energetic | 0.70–0.90 | 115–135 |
| Sleep / recovery | ambient, classical | peaceful | 0.15–0.30 | 55–70 |
