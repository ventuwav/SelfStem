from __future__ import annotations

import json

from app.structure_analyzer import (
    DEFAULT_CONFIG,
    add_activity,
    build_bar_grid,
    classify_sections,
    detect_beats_per_bar,
    detect_changes,
    detect_events,
    empty_analysis,
    estimate_bpm,
    normalize_feature,
    phrase_boundaries,
    _group_micro_regions,
)


def test_bar_grid_calculates_duration_from_beats() -> None:
    beats = [index * (60 / 126) for index in range(9)]
    bars = build_bar_grid(beats[-1], beats, beats[::4])

    assert len(bars) == 2
    assert bars[0] == {"bar": 1, "start_time": 0.0, "end_time": round(4 * 60 / 126, 6)}
    assert bars[1]["end_time"] == round(beats[-1], 6)


def test_beat_to_bar_conversion_defaults_to_four_four() -> None:
    beats = [index * 0.5 for index in range(12)]

    assert detect_beats_per_bar(beats, []) == 4
    assert estimate_bpm(beats) == 120.0
    assert [bar["start_time"] for bar in build_bar_grid(5.5, beats)] == [0.0, 2.0, 4.0]


def test_downbeats_can_select_a_repeated_unusual_meter() -> None:
    beats = [index * 0.5 for index in range(16)]

    assert detect_beats_per_bar(beats, beats[::3]) == 3


def test_phase_one_result_is_json_serializable() -> None:
    beats = [index * 0.5 for index in range(9)]
    result = empty_analysis(duration=4.0, beat_times=beats, key="A", scale="minor")

    assert result["track"]["time_signature"] == "4/4"
    assert result["grid"]["total_bars"] == 2
    assert json.loads(json.dumps(result))["track"]["key"] == "A"


def _features() -> list[dict]:
    return [
        {"bar": 1, "master": {"rms": 0.1, "spectral_centroid": 0.1, "onset_density": 0.1}, "stems": {"bass": {"rms": 0.0}, "drums": {"rms": 0.0}}},
        {"bar": 2, "master": {"rms": 0.9, "spectral_centroid": 0.9, "onset_density": 0.9}, "stems": {"bass": {"rms": 1.0}, "drums": {"rms": 1.0}}},
    ]


def test_feature_normalization_and_relative_stem_activity() -> None:
    assert normalize_feature([4, 4]) == [0.0, 0.0]
    features = add_activity(_features())
    assert features[0]["stems"]["bass"]["active"] is False
    assert features[1]["stems"]["bass"]["active"] is True


def test_change_phrase_classification_and_events_are_deterministic() -> None:
    features = add_activity(_features())
    changes = detect_changes(features)
    assert changes[1] > 0.18
    assert phrase_boundaries(changes) == [0, 1, 2]
    section = classify_sections(features, [0, 2], changes)[0]
    assert section["label"] in {"intro", "outro", "build", "drop", "break", "main"}
    assert 0 <= section["confidence"] <= 1
    assert {event["type"] for event in detect_events(features)} >= {"energy_rise", "stem_enter"}


def _bar_feature(bar: int, *, rms: float, drums_activity: float, bass_activity: float) -> dict:
    return {
        "bar": bar,
        "master": {"rms": rms, "spectral_centroid": 0.0, "onset_density": 0.0},
        "stems": {
            "drums": {"activity": drums_activity, "active": drums_activity >= 0.5, "high_energy": 0.0},
            "bass": {"activity": bass_activity, "active": bass_activity >= 0.5},
            "vocals": {"active": False},
        },
    }


def test_four_similar_8bar_phrases_merge_into_one_32bar_main_section() -> None:
    """Bars 1-32, four 8-bar phrases with the same drums/bass/energy character
    (e.g. a percussion fill every phrase doesn't change the macro reading).
    The old per-phrase classifier would surface four separate sections; the
    grouped classifier must fold them into one MAIN section, not one per
    phrase, matching "GROOVE GROOVE GROOVE GROOVE -> one MAIN, 32 bars"."""
    features = [_bar_feature(i + 1, rms=0.5, drums_activity=0.8, bass_activity=0.8) for i in range(32)]
    boundaries = [0, 8, 16, 24, 32]
    changes = [0.0] * 32

    sections = classify_sections(features, boundaries, changes, DEFAULT_CONFIG)

    assert len(sections) == 1
    assert sections[0]["label"] == "main"
    assert sections[0]["end_index"] - sections[0]["start_index"] == 32


def test_short_internal_change_is_absorbed_not_surfaced_as_its_own_section() -> None:
    """An 8-bar MAIN phrase, a 2-bar dip (a fill/break too short to be a real
    structural section), then another 8-bar MAIN phrase that reads the same
    as the first. min_macro_bars(8) means the 2-bar dip must fold into a
    neighbor instead of becoming its own top-level section -- and folding it
    into the first phrase must then let that grown phrase re-merge with the
    third, converging to one 18-bar group rather than stopping at two."""
    main = lambda i: _bar_feature(i, rms=0.5, drums_activity=0.8, bass_activity=0.8)
    # Comfortably clear of both bucket boundaries after dilution into the
    # surrounding 8-bar phrase (8*0.8 + 2*0.15 = 6.7/10 = 0.67 > 0.66), so
    # the merge doesn't hinge on exact floating-point rounding at the edge.
    dip = lambda i: _bar_feature(i, rms=0.1, drums_activity=0.15, bass_activity=0.15)
    features = [main(i + 1) for i in range(8)] + [dip(i + 9) for i in range(2)] + [main(i + 11) for i in range(8)]
    boundaries = [0, 8, 10, 18]

    groups = _group_micro_regions(features, boundaries, DEFAULT_CONFIG)

    assert groups == [(0, 18)]


def test_a_genuine_16bar_break_is_not_absorbed_and_is_labelled_break() -> None:
    """16 bars MAIN, 16 bars of substantially reduced drums/bass/energy, 16
    bars MAIN again. Unlike the short dip above, 16 bars clears
    min_macro_bars on its own, so this must survive grouping as its own
    section and be classified BREAK -- a real structural change must never
    be merged away just because it's flanked by similar material."""
    main = lambda i: _bar_feature(i, rms=0.6, drums_activity=0.8, bass_activity=0.8)
    quiet = lambda i: _bar_feature(i, rms=0.15, drums_activity=0.05, bass_activity=0.05)
    features = [main(i + 1) for i in range(16)] + [quiet(i + 17) for i in range(16)] + [main(i + 33) for i in range(16)]
    boundaries = [0, 16, 32, 48]
    changes = [0.0] * 48

    groups = _group_micro_regions(features, boundaries, DEFAULT_CONFIG)
    assert groups == [(0, 16), (16, 32), (32, 48)]

    sections = classify_sections(features, boundaries, changes, DEFAULT_CONFIG)
    labels = [section["label"] for section in sections]
    assert labels[1] == "break"
    assert "groove" not in labels and "breakdown" not in labels
