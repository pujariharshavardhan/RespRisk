"""Patient-id discovery for the Asthma Detection Dataset v2 (spec AC-1.2). Owner: WP2.

``discover_patient_ids(filenames, cfg)`` tries every regex of ``cfg.split.patient_id_regexes`` (each
with a named group ``pid``) against the file *basename* and keeps the regex with the highest coverage.
If that coverage is above ``cfg.split.min_id_coverage`` (default 0.5, "more than 50 %"), patient ids
are ``available``: matched files get the captured id and unmatched files become their own group.
Otherwise ``available = False`` and every clip is its own group (the Asthma split is then clip-level,
ICBHI stays patient-level; the data card and report say so).

Clip-level group ids are ``clip_<path without extension, '/' -> '_'>`` so they stay unique even when
two class folders hold the same file name (pass ``Class/file.wav`` style relative paths for that).

Returns ``(ids, info)`` with ``info = {coverage, n_ids, available, regex, n_files, n_matched,
clips_per_id_histogram}`` (contract 2.1 keys first; the rest are extras for the data card).
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import PurePosixPath
from typing import Iterable, Optional


def clip_group_id(name: str) -> str:
    """Group id used when a clip is its own group."""
    stem = PurePosixPath(str(name).replace("\\", "/")).with_suffix("").as_posix()
    return "clip_" + stem.replace("/", "_")


def _match(regex: re.Pattern, name: str) -> Optional[str]:
    posix = str(name).replace("\\", "/")
    base = PurePosixPath(posix).name
    # Try the bare file name first; then ``Class/file.wav`` so a regex can fold the class folder into
    # the id (the Kaggle Asthma set restarts its ``P<n>`` counter in every class folder).
    m = regex.match(base) or regex.match(posix)
    if not m:
        return None
    pid = m.groupdict().get("pid") or (m.group(1) if m.groups() else None)
    return pid or None


def discover_patient_ids(filenames: Iterable[str], cfg=None, regexes: Optional[list[str]] = None,
                         min_coverage: Optional[float] = None) -> tuple[list[str], dict]:
    names = [str(f) for f in filenames]
    if regexes is None:
        regexes = list(cfg.split.patient_id_regexes) if cfg is not None else []
    if min_coverage is None:
        min_coverage = float(cfg.split.min_id_coverage) if cfg is not None else 0.5

    best_regex, best_ids, best_cov = None, None, -1.0
    for pattern in regexes:
        rx = re.compile(pattern)
        ids = [_match(rx, n) for n in names]
        cov = (sum(i is not None for i in ids) / len(names)) if names else 0.0
        if cov > best_cov:
            best_regex, best_ids, best_cov = pattern, ids, cov
    best_cov = max(best_cov, 0.0)
    available = bool(names) and best_ids is not None and best_cov > min_coverage

    if available:
        ids = [pid if pid is not None else clip_group_id(n) for pid, n in zip(best_ids, names)]
        n_matched = sum(pid is not None for pid in best_ids)
    else:
        ids = [clip_group_id(n) for n in names]
        n_matched = 0 if best_ids is None else sum(pid is not None for pid in best_ids)

    per_id = Counter(ids)
    hist = Counter(per_id.values())
    info = {
        "coverage": round(float(best_cov), 6),
        "n_ids": len(per_id),
        "available": available,
        "regex": best_regex if available else None,
        "best_regex_tried": best_regex,
        "n_files": len(names),
        "n_matched": int(n_matched),
        "clips_per_id_histogram": {str(k): int(v) for k, v in sorted(hist.items())},
    }
    return ids, info
