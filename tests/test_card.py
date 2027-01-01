"""WP2: data card (AC-1.7) and data_summary.json merge."""
import json
import shutil
from pathlib import Path

from conftest import FIXTURE_AUDIO, make_fixture_cfg
from resprisk.data import card, qc
from resprisk.data.split import build_split


def test_card_from_pipeline(tmp_path):
    cfg = make_fixture_cfg(tmp_path)
    raw = tmp_path / "asthma"
    shutil.copytree(FIXTURE_AUDIO / "asthma", raw)
    (raw / "DOWNLOAD_INFO.json").write_text(json.dumps(
        {"url": "https://example.org/asthma", "version": "2", "downloaded_on": "2026-12-01", "licence": ""}))
    (raw / "LICENSE.txt").write_text("CC BY 4.0 (as found)")
    cfg.paths.asthma_raw = raw.as_posix()
    qc.run(cfg)
    build_split(cfg)
    path = card.write_card(cfg)
    text = path.read_text()
    assert path == Path(cfg.paths.results) / "data_card.md"
    assert "## Week-1 checklist" in text
    assert "| Asthma Detection Dataset v2 | done | done | done | done |" in text
    assert "| ICBHI 2017 | not done | not done | not done | not done |" in text
    assert "Asthma Detection Dataset Version 2" in text and "ICBHI 2017 Respiratory Sound Database" in text
    assert "CC BY 4.0 (as found)" in text
    assert "Removed files: **0**" in text
    assert "Patient ids **available**" in text
    assert "| Bronchiectasis | Bronchial | yes | 2 |" in text
    assert "| Bronchiolitis | Bronchial | yes | 2 |" in text
    assert "| URTI | dropped | no | 2 |" in text and "| LRTI | dropped | no |" in text
    assert "| COPD | COPD | no | 4 |" in text
    assert "| Asthma | 12 | 288 | 8 | 2 | 2 | 12 |" in text
    assert "## Clinical data" in text and "## Limitations" in text


def test_card_clip_level_and_empty(fixture_cfg):
    text = card.render(fixture_cfg, {})
    assert "Not run yet" in text and "## ICBHI 2017 diagnosis mapping" in text
    summary = {"patient_id": {"available": False, "coverage": 0.1, "n_ids": 60, "regex": None}, "qc_removed": 3}
    text = card.render(fixture_cfg, summary)
    assert "clip-level" in text and "Removed files: **3**" in text


def test_merge_summary_keeps_other_keys(tmp_path):
    cfg = make_fixture_cfg(tmp_path)
    card.merge_summary(cfg, {"clinical": {"a": 1}, "icbhi": {"n_recordings": 1, "x": 2}})
    data = card.merge_summary(cfg, {"icbhi": {"n_recordings": 5}, "seed": 42})
    assert data == {"clinical": {"a": 1}, "icbhi": {"n_recordings": 5, "x": 2}, "seed": 42}
    assert json.loads(card.summary_path(cfg).read_text()) == data
