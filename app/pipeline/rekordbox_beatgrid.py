"""Reuse a track's own Rekordbox analysis instead of re-detecting its beats.

If the source track for a job is already analyzed in the user's local
Rekordbox library, its ANLZ beat-grid data (read via pyrekordbox) is ground
truth: exact beat times and true bar position for the entire track, immune to
the failure modes beat_this and librosa both have on weak or sparse drums --
see beat_detect.py's module docstring. Rekordbox also stores a grid a user may
have hand-corrected in the app, which no audio-only detector can recover.

Matched by exact filename (extension stripped, case-insensitive) against the
local Rekordbox database -- the same normalization app/api/jobs.py applies to
a local upload's filename to produce job.title, so an exact string match is
the track itself, not a fuzzy guess.

Never raises. Any failure -- pyrekordbox not installed, no local Rekordbox
database, no exact match, an ambiguous match, or a match with no beat-grid
analysis -- returns None so the caller falls back to normal detection.
"""

from __future__ import annotations

import logging
from pathlib import Path

from app.core.config import REKORDBOX_BEATGRID

logger = logging.getLogger("selfstem.rekordbox")

# Cached like beat_detect.py's model cache: opening the database is one disk
# read of the whole library, and a failure (no pyrekordbox, no local install)
# is not going to start succeeding mid-process, so there is nothing to gain
# from retrying it on every job.
_db = None
_db_failed = False


def _get_db():
    global _db, _db_failed
    if REKORDBOX_BEATGRID == "off":
        return None
    if _db is not None or _db_failed:
        return _db
    try:
        from pyrekordbox import Rekordbox6Database

        _db = Rekordbox6Database()
        logger.info("rekordbox: local database opened")
    except Exception:
        logger.info("rekordbox: local database unavailable -- skipping beat-grid import")
        _db_failed = True
    return _db


def reset_db_cache() -> None:
    """Drop the cached database handle and failure flag. For tests."""
    global _db, _db_failed
    _db = None
    _db_failed = False


def _normalize(name: str) -> str:
    return Path(name).stem.strip().casefold()


def _find_content(db, title: str):
    target = _normalize(title)
    matches = [c for c in db.get_content() if c.FileNameL and _normalize(c.FileNameL) == target]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        # Deemix re-downloads and duplicate imports produce exact filename
        # collisions across different DjmdContent rows. Picking one at random
        # would silently coin-flip which analysis a job gets, so this is
        # treated the same as no match.
        logger.info("rekordbox: %d exact title matches for %r -- skipping (ambiguous)", len(matches), title)
        return None
    return None


def find_beat_grid(title: str | None) -> tuple[list[float], list[float]] | None:
    """(beat_times, downbeat_times) from the matched track's own beat grid.

    `downbeat_times` is the subset of `beat_times` Rekordbox marks as
    position 1 in the bar -- the same shape beat_detect.detect() returns for
    the beat_this backend, so this drops into compute_beat_grid's existing
    refine/gap-fill/consistency/extend pipeline unchanged.

    Returns None on any failure or when there is nothing usable to return.
    """
    if not title:
        return None
    db = _get_db()
    if db is None:
        return None
    try:
        content = _find_content(db, title)
        if content is None:
            return None
        files = db.read_anlz_files(content)
        dat = next((f for path, f in files.items() if path.suffix.upper() == ".DAT"), None)
        if dat is None:
            return None
        pqtz = next((t for t in dat.tags if t.type == "PQTZ"), None)
        if pqtz is None:
            return None
        beat_positions, _bpms, times = pqtz.get()
        if len(times) < 2:
            return None
    except Exception:
        logger.info("rekordbox: beat-grid lookup failed for %r", title, exc_info=True)
        return None

    beat_times = [float(t) for t in times]
    downbeat_times = [float(t) for t, pos in zip(times, beat_positions, strict=True) if pos == 1]
    logger.info(
        "rekordbox: matched %r (ID=%s) -- %d beats from its own analysis",
        title,
        content.ID,
        len(beat_times),
    )
    return beat_times, downbeat_times
