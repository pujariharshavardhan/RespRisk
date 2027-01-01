"""WP2: Asthma Detection Dataset v2 loader and download helper (AC-1.1)."""
import shutil
from pathlib import Path


from resprisk.data import asthma
from resprisk.data.labels import DISEASE

REPO = Path(__file__).resolve().parent.parent


def test_scan_fixture(fixture_cfg):
    df = asthma.scan(fixture_cfg)
    assert list(df.columns) == ["filepath", "label", "filename"]
    assert len(df) == 60
    assert df["label"].value_counts().to_dict() == {c: 12 for c in DISEASE}
    assert df["filepath"].tolist() == sorted(df["filepath"])
    assert all(fp.startswith("tests/fixtures/audio/asthma/") and "\\" not in fp for fp in df["filepath"])
    assert all((REPO / fp).is_file() for fp in df["filepath"])
    row = df[df["filename"] == "P301_1.wav"].iloc[0]
    assert row["label"] == "copd" and row["filepath"].endswith("COPD/P301_1.wav")


def test_scan_missing_folder(fixture_cfg, tmp_path):
    fixture_cfg.paths.asthma_raw = str(tmp_path / "nope")
    assert asthma.scan(fixture_cfg).empty


def test_quick_cap_keeps_whole_groups(fixture_cfg):
    full = asthma.scan(fixture_cfg)
    assert asthma.select(fixture_cfg, full).equals(full)     # 12 <= 40
    fixture_cfg.quick.max_clips_per_class = 4
    a = asthma.select(fixture_cfg)
    b = asthma.select(fixture_cfg)
    assert a.equals(b)
    assert a["label"].value_counts().to_dict() == {c: 4 for c in DISEASE}
    stems = a["filename"].str.split("_").str[0]
    assert (stems.value_counts() == 2).all()                  # patients kept whole
    fixture_cfg.quick_mode = False
    assert len(asthma.select(fixture_cfg)) == 60


def _no_kaggle(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "nokaggle"))


def test_download_manual_steps_without_credentials(fixture_cfg, tmp_path, monkeypatch, capsys):
    from resprisk.data.download import load_script
    _no_kaggle(monkeypatch, tmp_path)
    mod = load_script(fixture_cfg, "download_asthma")
    assert mod.kaggle_credentials_present() is False
    out = tmp_path / "raw" / "asthma"
    assert mod.main(["--out", str(out), "--no-wait"]) == 1
    text = capsys.readouterr().out
    assert "Manual download" in text and "Bronchial" in text


def test_download_check_existing_folders(fixture_cfg, tmp_path, monkeypatch, capsys):
    from resprisk.data.download import load_script
    _no_kaggle(monkeypatch, tmp_path)
    out = tmp_path / "asthma"
    shutil.copytree(REPO / "tests/fixtures/audio/asthma", out)
    mod = load_script(fixture_cfg, "download_asthma")
    assert mod.main(["--out", str(out), "--no-wait"]) == 0
    assert (out / "DOWNLOAD_INFO.json").is_file()
    assert "12 WAV" in capsys.readouterr().out


def test_download_command_registered():
    from resprisk.__main__ import build_parser
    parser = build_parser(warn=False)
    args = parser.parse_args(["download", "--asthma", "--quick"])
    assert args._module == "resprisk.data.download" and args.asthma is True
    for cmd in ("qc", "build-split", "eda"):
        assert parser.parse_args([cmd])._placeholder is None


def test_scan_matches_class_folders_case_insensitively(fixture_cfg, tmp_path):
    """The real Kaggle ZIP uses ``asthma, Bronchial, copd, healthy, pneumonia``."""
    import shutil
    from resprisk.data import asthma
    src = fixture_cfg.resolve(fixture_cfg.paths.asthma_raw)
    dst = tmp_path / "asthma_lower"
    for d in src.iterdir():
        if d.is_dir():
            name = d.name if d.name == "Bronchial" else d.name.lower()
            shutil.copytree(d, dst / name)
    cfg = fixture_cfg
    cfg.paths.asthma_raw = str(dst)
    df = asthma.scan(cfg)
    assert sorted(df["label"].unique()) == ["asthma", "bronchial", "copd", "healthy", "pneumonia"]
    assert len(df) == 60
