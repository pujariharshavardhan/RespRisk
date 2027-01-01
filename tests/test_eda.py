"""WP2: EDA figures and summary (AC-1.6)."""
from pathlib import Path

import numpy as np

from resprisk.data import eda
from resprisk.data.labels import DISEASE


def test_mel_shape(fixture_cfg):
    rng = np.random.default_rng(0)
    m = eda.mel_db(rng.standard_normal(64000).astype(np.float32), fixture_cfg)
    assert m.shape == (128, 251) and np.isfinite(m).all()


def test_eda_writes_figures(fixture_cfg, fixture_split):
    res = eda.run(fixture_cfg)
    out = Path(fixture_cfg.paths.eda)
    expected = eda.FIGURES + [f"fig_example_{c}.png" for c in DISEASE] + ["eda_summary.md"]
    for name in expected:
        p = out / name
        assert p.is_file() and p.stat().st_size > 1000 if name.endswith(".png") else p.is_file(), name
    assert set(expected) == set(res["files"])
    text = (out / "eda_summary.md").read_text()
    for disp in ("Asthma", "Bronchial", "COPD", "Healthy", "Pneumonia", "ICBHI"):
        assert disp in text
    assert res["n_clips"] == 60
