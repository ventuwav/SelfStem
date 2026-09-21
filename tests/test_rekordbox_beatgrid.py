from __future__ import annotations

import builtins

import pytest

from app.pipeline import rekordbox_beatgrid as rb


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    """The module caches its database handle and failure flag process-wide,
    same pattern as beat_detect.py's model cache."""
    rb.reset_db_cache()
    monkeypatch.setattr(rb, "REKORDBOX_BEATGRID", "auto")
    yield
    rb.reset_db_cache()


class _Content:
    def __init__(self, id_, filename):
        self.ID = id_
        self.FileNameL = filename


class _Tag:
    def __init__(self, type_, beat_positions=None, bpms=None, times=None):
        self.type = type_
        self._beats = beat_positions or []
        self._bpms = bpms or []
        self._times = times or []

    def get(self):
        import numpy as np

        return (
            np.array(self._beats, dtype=int),
            np.array(self._bpms, dtype=float),
            np.array(self._times, dtype=float),
        )


class _AnlzFile:
    def __init__(self, tags):
        self.tags = tags


class _FakeDb:
    def __init__(self, content, anlz_files):
        self._content = content
        self._anlz_files = anlz_files

    def get_content(self):
        return self._content

    def read_anlz_files(self, _content):
        return self._anlz_files


def _dat_path(name="ANLZ0000.DAT"):
    from pathlib import Path

    return Path(name)


# --- _normalize / _find_content ---------------------------------------------


def test_normalize_strips_extension_and_case():
    assert rb._normalize("Brunello - Illusions.mp3") == "brunello - illusions"
    assert rb._normalize("BRUNELLO - ILLUSIONS.MP3") == "brunello - illusions"


def test_find_content_exact_match():
    db = _FakeDb([_Content(1, "Track One.mp3"), _Content(2, "Track Two.mp3")], {})
    found = rb._find_content(db, "Track One")
    assert found is not None
    assert found.ID == 1


def test_find_content_no_match():
    db = _FakeDb([_Content(1, "Track One.mp3")], {})
    assert rb._find_content(db, "Nonexistent Track") is None


def test_find_content_ambiguous_match_is_treated_as_no_match():
    """Duplicate deemix downloads/re-imports can produce identical filenames
    across different DjmdContent rows; picking one at random would silently
    coin-flip which analysis a job gets."""
    db = _FakeDb([_Content(1, "Same Name.mp3"), _Content(2, "Same Name.mp3")], {})
    assert rb._find_content(db, "Same Name") is None


def test_find_content_ignores_entries_with_no_filename():
    db = _FakeDb([_Content(1, None), _Content(2, "Track.mp3")], {})
    found = rb._find_content(db, "Track")
    assert found is not None and found.ID == 2


# --- find_beat_grid ----------------------------------------------------------


def test_find_beat_grid_returns_none_without_a_title(monkeypatch):
    monkeypatch.setattr(rb, "_get_db", lambda: _FakeDb([], {}))
    assert rb.find_beat_grid(None) is None
    assert rb.find_beat_grid("") is None


def test_find_beat_grid_returns_none_when_database_unavailable(monkeypatch):
    monkeypatch.setattr(rb, "_get_db", lambda: None)
    assert rb.find_beat_grid("Some Track") is None


def test_find_beat_grid_returns_none_without_a_match(monkeypatch):
    db = _FakeDb([_Content(1, "Other Track.mp3")], {})
    monkeypatch.setattr(rb, "_get_db", lambda: db)
    assert rb.find_beat_grid("Some Track") is None


def test_find_beat_grid_returns_none_without_a_pqtz_tag(monkeypatch):
    content = _Content(1, "Some Track.mp3")
    dat = _AnlzFile([_Tag("PPTH")])
    db = _FakeDb([content], {_dat_path(): dat})
    monkeypatch.setattr(rb, "_get_db", lambda: db)
    assert rb.find_beat_grid("Some Track") is None


def test_find_beat_grid_returns_none_without_a_dat_file(monkeypatch):
    content = _Content(1, "Some Track.mp3")
    ext = _AnlzFile([_Tag("PQT2")])
    db = _FakeDb([content], {_dat_path("ANLZ0000.EXT"): ext})
    monkeypatch.setattr(rb, "_get_db", lambda: db)
    assert rb.find_beat_grid("Some Track") is None


def test_find_beat_grid_returns_none_with_too_few_beats(monkeypatch):
    content = _Content(1, "Some Track.mp3")
    pqtz = _Tag("PQTZ", beat_positions=[1], bpms=[120.0], times=[0.5])
    dat = _AnlzFile([pqtz])
    db = _FakeDb([content], {_dat_path(): dat})
    monkeypatch.setattr(rb, "_get_db", lambda: db)
    assert rb.find_beat_grid("Some Track") is None


def test_find_beat_grid_returns_beats_and_downbeats(monkeypatch):
    content = _Content(1, "Some Track.mp3")
    positions = [1, 2, 3, 4, 1, 2, 3, 4]
    times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    pqtz = _Tag("PQTZ", beat_positions=positions, bpms=[120.0] * 8, times=times)
    dat = _AnlzFile([pqtz])
    db = _FakeDb([content], {_dat_path(): dat})
    monkeypatch.setattr(rb, "_get_db", lambda: db)

    result = rb.find_beat_grid("Some Track")
    assert result is not None
    beat_times, downbeat_times = result
    assert beat_times == pytest.approx(times)
    assert downbeat_times == pytest.approx([0.0, 2.0])


def test_find_beat_grid_matches_by_stem_ignoring_extension_and_case(monkeypatch):
    content = _Content(1, "Brunello - Illusions.mp3")
    pqtz = _Tag("PQTZ", beat_positions=[1, 2], bpms=[120.0, 120.0], times=[0.0, 0.5])
    dat = _AnlzFile([pqtz])
    db = _FakeDb([content], {_dat_path(): dat})
    monkeypatch.setattr(rb, "_get_db", lambda: db)

    assert rb.find_beat_grid("brunello - illusions") is not None


def test_find_beat_grid_never_raises_on_a_broken_database(monkeypatch):
    class _BoomDb:
        def get_content(self):
            raise RuntimeError("database is corrupt")

    monkeypatch.setattr(rb, "_get_db", lambda: _BoomDb())
    assert rb.find_beat_grid("Some Track") is None


# --- _get_db caching and the off switch --------------------------------------


def test_off_switch_skips_the_lookup_without_importing(monkeypatch):
    monkeypatch.setattr(rb, "REKORDBOX_BEATGRID", "off")
    attempted = []
    real_import = builtins.__import__

    def _fake_import(name, *a, **k):
        if name == "pyrekordbox":
            attempted.append(1)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    assert rb._get_db() is None
    assert attempted == [], "must not even attempt to import pyrekordbox when off"


def test_database_open_failure_is_cached(monkeypatch):
    """A missing pyrekordbox install or missing local Rekordbox database is
    not going to start succeeding mid-process; retrying per job would cost a
    database-open attempt on every single job."""
    attempts = []
    real_import = builtins.__import__

    def _fake_import(name, *a, **k):
        if name == "pyrekordbox":
            attempts.append(1)
            raise ImportError("no module named pyrekordbox")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    assert rb._get_db() is None
    assert rb._get_db() is None
    assert len(attempts) == 1, "database open must only be attempted once"
