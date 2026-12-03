"""Local, deterministic musical structure analysis.

This module intentionally has no FastAPI, Demucs, registry, or persistence
dependencies.  Callers provide decoded audio, optional stems, and an optional
beat grid; the result is a JSON-serialisable dictionary.  This keeps the DSP
pipeline testable and makes its evidence available to the UI without coupling
it to the job runner.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import median
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class StructureConfig:
    """Tunable deterministic thresholds used by later analysis stages."""

    default_beats_per_bar: int = 4
    energy_change_threshold: float = 0.18
    spectral_change_threshold: float = 0.18
    stem_change_threshold: float = 0.20
    onset_change_threshold: float = 0.20
    phrase_lengths: tuple[int, ...] = (4, 8, 16, 32)
    phrase_alignment_weight: float = 0.25
    bass_enter_threshold: float = 0.35
    bass_exit_threshold: float = 0.20
    fill_density_multiplier: float = 1.8
    riser_min_bars: int = 3
    impact_threshold: float = 0.55
    section_confidence_threshold: float = 0.45
    # Macro-section grouping (classify_sections). A bar-accurate phrase
    # boundary is not the same thing as a top-level section: electronic
    # music repeats a groove for many phrases in a row with only small
    # internal variation, and that run is one MAIN section, not one per
    # phrase. min_macro_bars is the floor below which a classified region
    # is treated as an internal change and folded into a neighbor rather
    # than surfaced as its own top-level section.
    min_macro_bars: int = 8
    macro_state_low: float = 0.33
    macro_state_high: float = 0.66


DEFAULT_CONFIG = StructureConfig()


def _finite_sorted(values: Iterable[float]) -> list[float]:
    result: list[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number >= 0 and number != float("inf") and number == number:
            result.append(number)
    return sorted(set(result))


def estimate_bpm(beat_times: Iterable[float]) -> float | None:
    """Return BPM from the median positive beat interval, or ``None``."""
    beats = _finite_sorted(beat_times)
    intervals = [right - left for left, right in zip(beats, beats[1:], strict=False) if right > left]
    if not intervals:
        return None
    interval = median(intervals)
    return 60.0 / interval if interval > 0 else None


def detect_beats_per_bar(
    beat_times: Iterable[float], downbeat_times: Iterable[float], default: int = 4
) -> int:
    """Infer a stable meter from detected downbeats, falling back to 4/4.

    The existing beat tracker supplies downbeats when available.  We only
    accept a repeated integer spacing, so a stray downbeat cannot change the
    meter.  Audio-only meter inference is deliberately conservative.
    """
    beats = _finite_sorted(beat_times)
    downbeats = _finite_sorted(downbeat_times)
    if len(beats) < 2 or len(downbeats) < 3:
        return default
    indices: list[int] = []
    for downbeat in downbeats:
        nearest = min(range(len(beats)), key=lambda index: abs(beats[index] - downbeat))
        if abs(beats[nearest] - downbeat) <= 0.08:
            indices.append(nearest)
    spacings = [right - left for left, right in zip(indices, indices[1:], strict=False) if right > left]
    if len(spacings) < 2:
        return default
    candidate = int(round(median(spacings)))
    if not 2 <= candidate <= 16:
        return default
    agreeing = sum(abs(spacing - candidate) <= 1 for spacing in spacings)
    return candidate if agreeing / len(spacings) >= 0.75 else default


def build_bar_grid(
    duration: float,
    beat_times: Iterable[float],
    downbeat_times: Iterable[float] = (),
    beats_per_bar: int | None = None,
) -> list[dict[str, float | int]]:
    """Build contiguous, one-indexed bars from an actual beat grid.

    If the first detected beat is after time zero, a leading partial bar is
    retained.  This handles tracks that begin before the first clear downbeat
    without inventing a missing beat.  With no usable beat grid, callers get
    an empty grid rather than a hard-coded tempo.
    """
    if duration <= 0:
        return []
    beats = [beat for beat in _finite_sorted(beat_times) if beat <= duration]
    if len(beats) < 2:
        return []
    meter = beats_per_bar or detect_beats_per_bar(beats, downbeat_times)
    meter = max(1, int(meter))
    interval = median([right - left for left, right in zip(beats, beats[1:], strict=False)])
    starts: list[float] = [0.0] if beats[0] >= interval * 0.15 else []

    downbeats = _finite_sorted(downbeat_times)
    matched = [beat for beat in beats if any(abs(beat - downbeat) <= 0.08 for downbeat in downbeats)]
    if len(matched) >= 2:
        starts.extend(matched)
    else:
        starts.extend(beats[::meter])
    starts = sorted(set(round(start, 6) for start in starts if start < duration))
    if not starts:
        return []

    bars: list[dict[str, float | int]] = []
    for index, start in enumerate(starts, start=1):
        end = starts[index] if index < len(starts) else min(duration, start + meter * interval)
        if end <= start:
            continue
        bars.append({"bar": len(bars) + 1, "start_time": round(start, 6), "end_time": round(end, 6)})
    if bars and float(bars[-1]["end_time"]) < duration:
        bars[-1]["end_time"] = round(duration, 6)
    return bars


def empty_analysis(
    *,
    duration: float,
    beat_times: Iterable[float],
    downbeat_times: Iterable[float] = (),
    bpm: float | None = None,
    key: str | None = None,
    scale: str | None = None,
    beats_per_bar: int | None = None,
    config: StructureConfig = DEFAULT_CONFIG,
) -> dict:
    """Create the stable Phase-1 JSON document; later stages populate it."""
    meter = beats_per_bar or detect_beats_per_bar(
        beat_times, downbeat_times, config.default_beats_per_bar
    )
    bars = build_bar_grid(duration, beat_times, downbeat_times, meter)
    resolved_bpm = bpm if bpm is not None else estimate_bpm(beat_times)
    return {
        "version": 1,
        "track": {
            "bpm": round(resolved_bpm, 3) if resolved_bpm is not None else None,
            "key": key,
            "scale": scale,
            "time_signature": f"{meter}/4",
            "duration": round(float(duration), 6),
        },
        "grid": {
            "total_bars": len(bars),
            "beats_per_bar": meter,
            "beats": _finite_sorted(beat_times),
            "downbeats": _finite_sorted(downbeat_times),
            "bars": bars,
        },
        "sections": [],
        "events": [],
        "config": asdict(config),
    }


def normalize_feature(values: Iterable[float]) -> list[float]:
    """Robustly normalize one track feature to [0, 1] using its own range."""
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return []
    array[~np.isfinite(array)] = 0.0
    low, high = np.percentile(array, (10, 95))
    if high <= low + 1e-12:
        return [0.0] * len(array)
    return np.clip((array - low) / (high - low), 0, 1).round(6).tolist()


def _band_energy(y: np.ndarray, sr: int, low: float, high: float) -> float:
    import librosa

    spectrum = np.abs(librosa.stft(y, n_fft=min(2048, max(256, len(y)))) ) ** 2
    frequencies = librosa.fft_frequencies(sr=sr, n_fft=(spectrum.shape[0] - 1) * 2)
    selected = spectrum[(frequencies >= low) & (frequencies < high)]
    return float(selected.mean()) if selected.size else 0.0


def _bar_feature(y: np.ndarray, sr: int, start: float, end: float, stem: str | None = None) -> dict[str, float]:
    import librosa

    part = y[max(0, round(start * sr)) : max(0, round(end * sr))]
    if part.size < 32:
        return {"rms": 0.0, "peak": 0.0, "onset_density": 0.0}
    hop = min(512, max(64, len(part) // 16))
    rms = float(np.sqrt(np.mean(part**2)))
    onset = librosa.onset.onset_strength(y=part, sr=sr, hop_length=hop)
    onset_density = float(np.count_nonzero(onset > np.percentile(onset, 75)) / max(1, end - start))
    result = {"rms": rms, "peak": float(np.max(np.abs(part))), "onset_density": onset_density}
    if stem is None:
        centroid = librosa.feature.spectral_centroid(y=part, sr=sr, hop_length=hop)
        bandwidth = librosa.feature.spectral_bandwidth(y=part, sr=sr, hop_length=hop)
        rolloff = librosa.feature.spectral_rolloff(y=part, sr=sr, hop_length=hop)
        result.update({
            "spectral_centroid": float(centroid.mean()),
            "spectral_bandwidth": float(bandwidth.mean()),
            "spectral_rolloff": float(rolloff.mean()),
            "spectral_flux": float(np.abs(np.diff(onset)).mean()) if len(onset) > 1 else 0.0,
            "zero_crossing_rate": float(librosa.feature.zero_crossing_rate(part, hop_length=hop).mean()),
        })
    else:
        result.update({
            "low_energy": _band_energy(part, sr, 20, 250),
            "mid_energy": _band_energy(part, sr, 250, 2000),
            "high_energy": _band_energy(part, sr, 2000, sr / 2),
        })
        if stem == "drums":
            result["transient_density"] = onset_density
        if stem in {"bass", "vocals", "other", "piano", "guitar"}:
            result["spectral_energy"] = result["low_energy"] + result["mid_energy"] + result["high_energy"]
    return result


def extract_bar_features(
    master: np.ndarray, sr: int, bars: list[dict[str, float | int]], stems: dict[str, np.ndarray] | None = None
) -> list[dict]:
    """Extract and per-track normalize measurable master/stem bar features."""
    stems = stems or {}
    output = [{"bar": bar["bar"], "master": _bar_feature(master, sr, float(bar["start_time"]), float(bar["end_time"]))} for bar in bars]
    for name, audio in stems.items():
        if not isinstance(audio, np.ndarray):
            continue
        raw = [_bar_feature(audio, sr, float(bar["start_time"]), float(bar["end_time"]), name) for bar in bars]
        for key in {key for item in raw for key in item}:
            normalized = normalize_feature(item.get(key, 0.0) for item in raw)
            for item, value in zip(raw, normalized, strict=True):
                item[key] = value
        for destination, source in zip(output, raw, strict=True):
            destination.setdefault("stems", {})[name] = source
    for key in {key for item in output for key in item["master"]}:
        normalized = normalize_feature(item["master"].get(key, 0.0) for item in output)
        for item, value in zip(output, normalized, strict=True):
            item["master"][key] = value
    return output


def add_activity(features: list[dict]) -> list[dict]:
    """Add relative continuous/binary activity, never an absolute dB gate."""
    names = {name for item in features for name in item.get("stems", {})}
    for name in names:
        energies = [item.get("stems", {}).get(name, {}).get("rms", 0.0) for item in features]
        floor, ceiling = np.percentile(energies, (15, 90)) if energies else (0.0, 0.0)
        scale = max(1e-9, ceiling - floor)
        for item, energy in zip(features, energies, strict=True):
            activity = float(np.clip((energy - floor) / scale, 0, 1))
            item["stems"][name]["activity"] = round(activity, 6)
            item["stems"][name]["active"] = activity >= 0.2
    return features


def detect_changes(features: list[dict], config: StructureConfig = DEFAULT_CONFIG) -> list[float]:
    """Objective weighted boundary scores; labels are intentionally absent."""
    scores = [0.0]
    for previous, current in zip(features, features[1:], strict=False):
        master = abs(current["master"].get("rms", 0) - previous["master"].get("rms", 0))
        spectral = abs(current["master"].get("spectral_centroid", 0) - previous["master"].get("spectral_centroid", 0))
        onset = abs(current["master"].get("onset_density", 0) - previous["master"].get("onset_density", 0))
        names = set(current.get("stems", {})) | set(previous.get("stems", {}))
        stem = np.mean([abs(current.get("stems", {}).get(n, {}).get("activity", 0) - previous.get("stems", {}).get(n, {}).get("activity", 0)) for n in names]) if names else 0.0
        scores.append(round(float((master + spectral + onset + stem) / 4), 6))
    return scores


def phrase_boundaries(change_scores: list[float], config: StructureConfig = DEFAULT_CONFIG) -> list[int]:
    """Select structural boundaries with a preference, never a requirement, for phrases."""
    if len(change_scores) < 2:
        return [0]
    boundaries = [0]
    # The phrase-length bonus should only nudge a borderline change into a
    # boundary, never manufacture one out of near-zero audio evidence on its
    # own. phrase_alignment_weight can exceed energy_change_threshold under
    # the default config (0.25 > 0.18), so an unguarded additive bonus alone
    # already clears the threshold on every single phrase-length-aligned bar
    # regardless of the actual audio -- this floor requires some real signal
    # first (#2: 220-bar track produced 110 near-identical 1-4 bar sections).
    signal_floor = config.energy_change_threshold * 0.4
    for index in range(1, len(change_scores)):
        distance = index - boundaries[-1]
        phrase_bonus = max((1.0 if distance % length == 0 else 0.0) for length in config.phrase_lengths)
        score = change_scores[index] + config.phrase_alignment_weight * phrase_bonus
        if change_scores[index] >= signal_floor and score >= config.energy_change_threshold:
            boundaries.append(index)
    if boundaries[-1] != len(change_scores):
        boundaries.append(len(change_scores))
    return boundaries


def _mean(items: list[dict], path: tuple[str, ...]) -> float:
    values = []
    for item in items:
        value: object = item
        for key in path:
            if not isinstance(value, dict):
                value = 0.0
                break
            value = value.get(key, 0.0)
        values.append(float(value) if isinstance(value, (int, float)) else 0.0)
    return float(np.mean(values)) if values else 0.0


def _coarse_state(span: list[dict], config: StructureConfig) -> tuple[int, int, int]:
    """A 3x3x3 bucketed (energy, drums, bass) fingerprint for GROUPING only --
    never shown to the user. Two phrases with slightly different confidence
    scores but the same coarse character (e.g. two "groove" phrases where the
    only difference is a percussion fill) get the same fingerprint and merge
    into one macro-section, rather than surfacing as separate top-level
    sections the way exact-label equality would require."""

    def bucket(value: float) -> int:
        if value < config.macro_state_low:
            return 0
        if value < config.macro_state_high:
            return 1
        return 2

    energy = _mean(span, ("master", "rms"))
    drums = _mean(span, ("stems", "drums", "activity"))
    bass = _mean(span, ("stems", "bass", "activity"))
    return (bucket(energy), bucket(drums), bucket(bass))


def _group_micro_regions(
    features: list[dict], boundaries: list[int], config: StructureConfig
) -> list[tuple[int, int]]:
    """Turn phrase_boundaries()'s fine-grained boundaries into macro-section
    boundaries: merge adjacent phrases with the same coarse fingerprint, then
    fold any section still under min_macro_bars into a neighbor (an internal
    change, not a structural one) -- except the very first/last region, which
    may legitimately be a short intro/outro. This is a grouping step only:
    it does not touch detect_changes/phrase_boundaries (segmentation) or the
    per-bar features themselves, just how the resulting spans are bundled
    before classify_sections labels them."""
    spans = list(zip(boundaries, boundaries[1:], strict=False))
    if not spans:
        return spans
    groups: list[list[int]] = [[start, end] for start, end in spans]

    def fingerprint(start: int, end: int) -> tuple[int, int, int]:
        return _coarse_state(features[start:end], config)

    # Fixed point: merging two groups (either pass below) can newly align a
    # group's fingerprint with a neighbor it didn't match before it grew, or
    # newly drop it under min_macro_bars, so both passes repeat until neither
    # changes anything -- a single pass over each would leave e.g. an X-Y-X
    # run with Y absorbed into the first X as two still-separate X groups
    # instead of the one macro-section they actually are.
    changed = True
    while changed:
        changed = False

        merged: list[list[int]] = [groups[0]]
        for start, end in groups[1:]:
            if fingerprint(*merged[-1]) == fingerprint(start, end):
                merged[-1][1] = end
                changed = True
            else:
                merged.append([start, end])
        groups = merged

        for index in range(1, len(groups) - 1):
            start, end = groups[index]
            if end - start < config.min_macro_bars:
                groups[index - 1][1] = end
                del groups[index]
                changed = True
                break

    return [(start, end) for start, end in groups]


def _merge_undersized_leading_edge(
    features: list[dict], macro_boundaries: list[tuple[int, int]], config: StructureConfig
) -> list[tuple[int, int]]:
    """Reunite the first macro-group with the next when it's undersized and
    the two aren't really separated by anything.

    The first group is protected from the min_macro_bars fold in
    _group_micro_regions -- correctly so, since a genuinely short real intro
    must survive on its own. But that protection has a blind spot: a smooth,
    gradually building intro can drift across one of _coarse_state's bucket
    edges (macro_state_low/high) purely by chance, with no real jump in the
    audio at that bar. Fingerprint-merging requires an exact bucket match, so
    that drift alone is enough to wall the first few bars off forever as
    their own tiny group. If there's no real transition at the boundary (the
    last bar of the first group and the first bar of the next read as
    essentially the same energy), it's the same section, not two.
    """
    if len(macro_boundaries) <= 1:
        return list(macro_boundaries)
    start0, end0 = macro_boundaries[0]
    if end0 - start0 >= config.min_macro_bars:
        return list(macro_boundaries)
    start1, end1 = macro_boundaries[1]
    last_of_first = _mean(features[end0 - 1 : end0], ("master", "rms"))
    first_of_next = _mean(features[start1 : start1 + 1], ("master", "rms"))
    if abs(first_of_next - last_of_first) >= config.energy_change_threshold:
        return list(macro_boundaries)  # a real jump -- leave the short first group alone
    return [(start0, end1)] + list(macro_boundaries[2:])


def _split_leading_buildup(
    features: list[dict], macro_boundaries: list[tuple[int, int]], config: StructureConfig
) -> list[tuple[int, int]]:
    """Carve a genuine gradual buildup off the front of the first macro-group.

    A real intro (bass/atmosphere ramping in from near-silence before the
    beat locks in) is made of many bar-to-bar changes too small and too
    noisy, individually, to survive as their own regions -- so the normal
    grouping pass folds the whole ramp into whatever comes after it, and no
    Intro is ever detected. Rather than touch that grouping algorithm (whose
    fold+refingerprint interaction is doing real, hard-to-reproduce
    consolidation work elsewhere), this looks only at the very first
    resulting group, and only asks: does it start well below its own
    settled/plateau energy and then climb to that plateau and hold it for a
    real stretch? If so, split there. A track that already opens at
    essentially its own plateau energy (no genuine ramp) is left untouched.
    """
    if not macro_boundaries:
        return list(macro_boundaries)
    start, end = macro_boundaries[0]
    span_len = end - start
    if span_len < config.min_macro_bars * 2:
        return list(macro_boundaries)

    energies = [_mean(features[i : i + 1], ("master", "rms")) for i in range(start, end)]
    settled = sum(energies[-config.min_macro_bars :]) / config.min_macro_bars
    if settled <= 1e-6:
        return list(macro_boundaries)  # nothing to ramp toward -- leave silence handling to _merge_silent_edges
    lead = sum(energies[:2]) / 2
    if lead >= 0.5 * settled or lead >= 0.5:
        return list(macro_boundaries)  # already opens near its own plateau -- no real ramp

    plateau_floor = 0.7 * settled
    split_at = None
    for i in range(len(energies) - config.min_macro_bars + 1):
        if all(value >= plateau_floor for value in energies[i : i + config.min_macro_bars]):
            split_at = i
            break
    if split_at is None or split_at < 4 or (span_len - split_at) < config.min_macro_bars:
        return list(macro_boundaries)

    split_index = start + split_at
    return [(start, split_index), (split_index, end)] + list(macro_boundaries[1:])


def _merge_silent_edges(
    features: list[dict], macro_boundaries: list[tuple[int, int]], config: StructureConfig
) -> list[tuple[int, int, int, int]]:
    """Absorb true digital silence at the track's outer macro boundaries.

    Quiet musical passages remain eligible for classification: this guard is
    deliberately limited to the first and last groups. Silence is judged on
    master energy alone -- a per-stem "every stem must also be near zero"
    check looks stricter but is unreliable in practice: extract_bar_features
    and add_activity() both normalize stem loudness per-track (percentile
    floor/ceiling), so a stem that's sparse across the WHOLE track (e.g. an
    occasional piano or guitar hit) has a narrow floor-to-ceiling range, and
    ordinary noise-floor residue during genuine silence can normalize to a
    non-trivial "activity" reading purely from that narrow range -- not from
    anything actually audible. Master rms is never stem-normalized this way:
    if the full mix reads as silent, nothing in it can be genuinely audible,
    regardless of what a normalized-into-noise stem reading claims.
    Each returned tuple is ``(display_start, display_end, feature_start,
    feature_end)``: the display range retains absorbed silence, while the
    feature range omits it from classification.
    """
    del config  # Kept in the helper signature with the other grouping stages.
    silence_epsilon = 0.02

    def is_silent(start: int, end: int) -> bool:
        span = features[start:end]
        return bool(span) and _mean(span, ("master", "rms")) < silence_epsilon

    groups = [(start, end, start, end) for start, end in macro_boundaries]
    if len(groups) <= 1:
        return groups

    if is_silent(*groups[0][:2]):
        silent_start, _, _, _ = groups[0]
        _, second_end, second_feature_start, second_feature_end = groups[1]
        groups[1] = (silent_start, second_end, second_feature_start, second_feature_end)
        del groups[0]

    if len(groups) > 1 and is_silent(*groups[-1][:2]):
        previous_start, _, previous_feature_start, previous_feature_end = groups[-2]
        last_end = groups[-1][1]
        groups[-2] = (previous_start, last_end, previous_feature_start, previous_feature_end)
        del groups[-1]

    return groups


def classify_sections(features: list[dict], boundaries: list[int], change_scores: list[float], config: StructureConfig = DEFAULT_CONFIG) -> list[dict]:
    """Group phrase boundaries into macro-sections, then classify each one
    using transparent feature scores and confidence margins."""
    result = []
    total = max(1, len(features))
    macro_boundaries = _group_micro_regions(features, boundaries, config)
    macro_boundaries = _merge_undersized_leading_edge(features, macro_boundaries, config)
    macro_boundaries = _split_leading_buildup(features, macro_boundaries, config)
    macro_boundaries = _merge_silent_edges(features, macro_boundaries, config)
    for index, (start, end, feature_start, feature_end) in enumerate(macro_boundaries):
        # ``start``/``end`` describe the UI-visible section and may include
        # absorbed digital silence. Scores must only represent the musical
        # bars, so never let that silence dilute means or fabricate a slope.
        span = features[feature_start:feature_end] or features[start:end]
        energy = _mean(span, ("master", "rms")); drums = _mean(span, ("stems", "drums", "activity")); bass = _mean(span, ("stems", "bass", "activity"))
        onset = _mean(span, ("master", "onset_density")); high = _mean(span, ("stems", "drums", "high_energy"))
        active = _mean(span, ("stems", "drums", "active")) + _mean(span, ("stems", "bass", "active")) + _mean(span, ("stems", "vocals", "active"))
        slope = (span[-1]["master"].get("rms", 0) - span[0]["master"].get("rms", 0)) if len(span) > 1 else 0.0
        entry_drop = max(0, features[feature_start - 1]["master"].get("rms", 0) - span[0]["master"].get("rms", 0)) if feature_start > 0 else 0.0
        prior_change = change_scores[feature_start] if feature_start < len(change_scores) else 0.0
        scores = {
            "intro": (1 - energy) * 0.5 + (1 - min(active, 1)) * 0.3 + (0.25 if start == 0 else 0),
            "outro": (1 - energy) * 0.4 + max(0, -slope) * 0.4 + (0.25 if end >= total else 0),
            "build": max(0, slope) * 0.5 + onset * 0.2 + high * 0.2 + prior_change * 0.1,
            "drop": energy * 0.35 + drums * 0.25 + bass * 0.25 + onset * 0.15 + prior_change * 0.15,
            "break": (1 - drums) * 0.35 + (1 - bass) * 0.3 + (1 - energy) * 0.25,
            "main": drums * 0.4 + bass * 0.35 + energy * 0.15 + (1 - min(1, abs(slope) * 3)) * 0.1,
        }
        terminal_decay = max(entry_drop, max(0, -slope))
        if index == len(macro_boundaries) - 1 and energy <= 0.5 and terminal_decay >= 0.05:
            # A quiet final span earns an outro preference only when it was
            # actually entered or sustained as a decay; scale it to that
            # evidence so a weak transition cannot create high confidence.
            scores["outro"] += min(0.3, terminal_decay * 0.6)
        if index == 0 and slope >= 0.05:
            # The leading span's own energy climbing across its span is
            # direct evidence of a real buildup, regardless of which stem is
            # doing the climbing -- unlike the "active" term above, this
            # doesn't penalize a bass-first ramp just because bass already
            # crosses the activity threshold before drums do. Same cap/scale
            # as the outro bonus above, for the symmetric case.
            scores["intro"] += min(0.3, slope * 0.6)
        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        label, score = ordered[0]; margin = score - ordered[1][1]
        result.append({"label": label, "confidence": round(float(np.clip(score * 0.7 + margin * 0.3, 0, 1)), 3), "start_index": start, "end_index": end})
    # Adjacent macro-sections that still landed on the same label (grouping
    # is on coarse fingerprint, classification is on the finer score dict, so
    # this can still happen) are one continuous section, not two -- merge
    # them, weighting confidence by bar span so a long confident run isn't
    # diluted by a short uncertain one.
    merged: list[dict] = []
    for entry in result:
        if merged and merged[-1]["label"] == entry["label"]:
            previous = merged[-1]
            previous_len = previous["end_index"] - previous["start_index"]
            entry_len = entry["end_index"] - entry["start_index"]
            total_len = previous_len + entry_len
            if total_len:
                previous["confidence"] = round(
                    (previous["confidence"] * previous_len + entry["confidence"] * entry_len) / total_len, 3
                )
            previous["end_index"] = entry["end_index"]
        else:
            merged.append(dict(entry))
    return merged


def detect_events(features: list[dict], config: StructureConfig = DEFAULT_CONFIG) -> list[dict]:
    events: list[dict] = []
    for index in range(1, len(features)):
        bar = int(features[index]["bar"]); now, old = features[index], features[index - 1]
        delta = now["master"].get("rms", 0) - old["master"].get("rms", 0)
        if abs(delta) >= config.energy_change_threshold:
            events.append({"bar": bar, "type": "energy_rise" if delta > 0 else "energy_drop", "confidence": round(abs(delta), 3)})
        for stem in set(now.get("stems", {})) | set(old.get("stems", {})):
            activity = now.get("stems", {}).get(stem, {}).get("activity", 0); previous = old.get("stems", {}).get(stem, {}).get("activity", 0)
            if previous < config.bass_enter_threshold <= activity:
                events.append({"bar": bar, "type": "stem_enter", "stem": stem, "confidence": round(activity - previous, 3)})
            if previous >= config.bass_exit_threshold > activity:
                events.append({"bar": bar, "type": "stem_exit", "stem": stem, "confidence": round(previous - activity, 3)})
        if now["master"].get("onset_density", 0) > max(0.01, old["master"].get("onset_density", 0)) * config.fill_density_multiplier:
            events.append({"bar": bar, "type": "fill", "confidence": round(now["master"]["onset_density"], 3)})
        if old["master"].get("rms", 0) < 0.3 and now["master"].get("rms", 0) >= config.impact_threshold:
            events.append({"bar": bar, "type": "impact", "confidence": round(now["master"]["rms"], 3)})
    for start in range(len(features) - config.riser_min_bars + 1):
        span = features[start : start + config.riser_min_bars]
        highs = [item.get("stems", {}).get("drums", {}).get("high_energy", item["master"].get("spectral_centroid", 0)) for item in span]
        if all(right > left for left, right in zip(highs, highs[1:], strict=False)):
            events.append({"bar_start": int(span[0]["bar"]), "bar_end": int(span[-1]["bar"]), "type": "riser", "confidence": round(float(highs[-1] - highs[0]), 3)})
    return events


def analyze_audio(master: np.ndarray, sr: int, duration: float, beat_times: Iterable[float], *, stems: dict[str, np.ndarray] | None = None, downbeat_times: Iterable[float] = (), bpm: float | None = None, key: str | None = None, scale: str | None = None, config: StructureConfig = DEFAULT_CONFIG) -> dict:
    """Run the complete deterministic DSP pipeline on decoded local audio."""
    result = empty_analysis(duration=duration, beat_times=beat_times, downbeat_times=downbeat_times, bpm=bpm, key=key, scale=scale, config=config)
    features = add_activity(extract_bar_features(master, sr, result["grid"]["bars"], stems))
    changes = detect_changes(features, config); boundaries = phrase_boundaries(changes, config); regions = classify_sections(features, boundaries, changes, config)
    events = detect_events(features, config)
    result["features"] = features; result["change_scores"] = changes; result["events"] = events
    result["sections"] = [{"id": index + 1, "label": region["label"], "start_bar": features[region["start_index"]]["bar"], "end_bar": features[region["end_index"] - 1]["bar"], "duration_bars": region["end_index"] - region["start_index"], "start_time": result["grid"]["bars"][region["start_index"]]["start_time"], "end_time": result["grid"]["bars"][region["end_index"] - 1]["end_time"], "confidence": region["confidence"], "elements": [name for name, value in features[region["start_index"]].get("stems", {}).items() if value.get("active")], "events": [event for event in events if region["start_index"] < event.get("bar", event.get("bar_start", 0)) <= region["end_index"]]} for index, region in enumerate(regions)]
    return result
