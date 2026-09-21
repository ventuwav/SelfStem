"""Prototype: replace a job's detected beats.json with Rekordbox's own beat grid.

Experiment for the "does Rekordbox's human-verified grid fix the ruler bar
count better than our own detection" question (see STRUCTURE_ANALYZER_SPEC.md
discussion / 2026-09-21 checkpoint). Not wired into the pipeline -- this is a
standalone CLI to try it on one job and compare, matched by track title
against the local Rekordbox library via pyrekordbox.

Usage:
    python scripts/rekordbox_beatgrid_import.py <job_id> "<title fragment>"

Writes stems/beats.json.selfstem-backup (if not already present) before
overwriting stems/beats.json, so the original detection is never lost.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

JOBS_DIR = Path(__file__).resolve().parent.parent / "jobs"


def find_content(db, title_fragment: str):
    matches = [
        c for c in db.get_content() if c.FileNameL and title_fragment.lower() in c.FileNameL.lower()
    ]
    if not matches:
        raise SystemExit(f"no Rekordbox track matched {title_fragment!r}")
    if len(matches) > 1:
        print(f"multiple matches for {title_fragment!r}, using the first:", file=sys.stderr)
        for c in matches:
            print(f"  ID={c.ID} {c.FolderPath}", file=sys.stderr)
    return matches[0]


def beats_to_bars(beat_positions: list[int]) -> list[dict]:
    """Rekordbox's PQTZ beat field is the 1-indexed position within the bar
    (1 = downbeat). Convert to SelfStem's bars schema: a mark per beat index
    only where the bar length changes, matching
    app/pipeline/beatgrid.py::_downbeats_to_bars's output shape.
    """
    downbeat_idx = [i for i, b in enumerate(beat_positions) if b == 1]
    if len(downbeat_idx) < 2:
        return []
    spans = list(zip(downbeat_idx, downbeat_idx[1:]))
    bars = [{"beat": spans[0][0], "beats_per_bar": spans[0][1] - spans[0][0]}]
    current = bars[0]["beats_per_bar"]
    for a, b in spans[1:]:
        n = b - a
        if n != current:
            bars.append({"beat": a, "beats_per_bar": n})
            current = n
    return bars


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    job_id, title_fragment = sys.argv[1], sys.argv[2]

    stems_dir = JOBS_DIR / job_id / "stems"
    existing_path = stems_dir / "beats.json"
    if not existing_path.is_file():
        raise SystemExit(f"no existing beats.json for job {job_id} at {existing_path}")
    existing = json.loads(existing_path.read_text(encoding="utf-8"))

    from pyrekordbox import Rekordbox6Database

    db = Rekordbox6Database()
    content = find_content(db, title_fragment)
    print(f"matched Rekordbox track: ID={content.ID} {content.FolderPath}")

    files = db.read_anlz_files(content)
    dat = next(f for path, f in files.items() if path.name == "ANLZ0000.DAT")
    pqtz = next(t for t in dat.tags if t.type == "PQTZ")
    beat_positions, bpms, times = pqtz.get()

    bars = beats_to_bars(list(beat_positions))
    duration = existing.get("duration", float(times[-1]) if len(times) else 0.0)

    grid = {
        "version": 1,
        "source": "rekordbox",
        "detector": "rekordbox",
        "bars": bars,
        "bpm": round(float(bpms.mean()), 3) if len(bpms) else 0.0,
        "duration": duration,
        "confidence": None,
        "interval_cv": None,
        "irregularity": None,
        "refined": 0,
        "corrected": 0,
        "onsets": existing.get("onsets", []),
        "detected": len(times),
        "extrapolated_head": 0,
        "extrapolated_tail": 0,
        "gap_filled": 0,
        "phase_shifted": False,
        "beats": [round(float(t), 6) for t in times],
    }

    backup_path = stems_dir / "beats.json.selfstem-backup"
    if not backup_path.is_file():
        backup_path.write_text(json.dumps(existing), encoding="utf-8")
        print(f"backed up original detection to {backup_path}")
    else:
        print(f"backup already exists at {backup_path}, leaving it as-is")

    existing_path.write_text(json.dumps(grid), encoding="utf-8")
    print(
        f"wrote Rekordbox grid: {len(grid['beats'])} beats, {len(bars)} bar mark(s), "
        f"bpm={grid['bpm']} (was: {existing.get('detected')} detected beats, "
        f"{len(existing.get('bars', []))} bar marks, bpm={existing.get('bpm')})"
    )


if __name__ == "__main__":
    main()
