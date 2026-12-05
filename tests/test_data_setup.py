"""A missing or changed raw file is a hard error that names the file, its folder and where to get it."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mgrsent import data  # noqa: E402

URL = "https://drive.usercontent.google.com/download?id=abc&export=download&confirm=t"


def _setup(tmp_path, monkeypatch, files: dict[str, bytes], manifest_extra: dict | None = None):
    """A raw folder with an automatic source (auto.csv), a manual SRAF archive and a derived count file."""
    raw = tmp_path / "raw"
    (raw / "sraf" / "cleaned").mkdir(parents=True)
    (raw / "sraf" / "derived").mkdir(parents=True)
    content = {"auto.csv": b"a,b\n1,2\n", "sraf/cleaned/10-X_C_2021.zip": b"zipbytes",
               "sraf/derived/text_counts_2021.csv.gz": b"counts"}
    man = {}
    for key, f in (("auto", "auto.csv"), ("sraf_cleaned_2021", "sraf/cleaned/10-X_C_2021.zip"),
                   ("text_counts_2021", "sraf/derived/text_counts_2021.csv.gz")):
        p = raw / f
        p.write_bytes(content[f])
        man[key] = {"file": f, "url": "derived: scripts/build_text_counts.py" if key.startswith("text") else URL,
                    "downloaded": "2026-12-05", "bytes": p.stat().st_size, "sha256": data.sha256(p)}
    man.update(manifest_extra or {})
    (raw / "manifest.json").write_text(json.dumps(man))
    for f, b in files.items():                       # overrides: None deletes the file, bytes replace it
        if b is None:
            (raw / f).unlink()
        else:
            (raw / f).write_bytes(b)
    monkeypatch.setattr(data, "SOURCES", {"auto": ("auto.csv", URL)})
    monkeypatch.setattr(data, "urlopen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no download")))
    return raw


def test_all_present_and_matching_passes_without_download(tmp_path, monkeypatch):
    raw = _setup(tmp_path, monkeypatch, {})
    assert set(data.download_all(raw)) == {"auto", "sraf_cleaned_2021", "text_counts_2021"}


def test_missing_manual_archive_is_a_hard_error_naming_file_folder_and_source(tmp_path, monkeypatch):
    raw = _setup(tmp_path, monkeypatch, {"sraf/cleaned/10-X_C_2021.zip": None})
    with pytest.raises(data.DataError) as e:
        data.download_all(raw)
    msg = str(e.value)
    assert "10-X_C_2021.zip" in msg and "data/raw/sraf/cleaned/10-X_C_2021.zip" in msg
    assert URL in msg and data.SRAF_PAGE in msg


def test_changed_file_is_a_hard_error(tmp_path, monkeypatch):
    raw = _setup(tmp_path, monkeypatch, {"auto.csv": b"a,b\n1,3\n"})
    with pytest.raises(data.DataError, match=r"Checksum of data/raw/auto\.csv differs"):
        data.download_all(raw)


def test_same_size_different_content_is_caught(tmp_path, monkeypatch):
    raw = _setup(tmp_path, monkeypatch, {"sraf/cleaned/10-X_C_2021.zip": b"zipbyteX"})   # same length
    with pytest.raises(data.DataError, match="10-X_C_2021.zip"):
        data.download_all(raw)


def test_missing_derived_counts_are_allowed_but_changed_ones_are_not(tmp_path, monkeypatch):
    raw = _setup(tmp_path, monkeypatch, {"sraf/derived/text_counts_2021.csv.gz": None})
    data.download_all(raw)                            # rebuilt later by run_all
    raw2 = _setup(tmp_path / "b", monkeypatch, {"sraf/derived/text_counts_2021.csv.gz": b"countX"})
    with pytest.raises(data.DataError, match="build_text_counts"):
        data.download_all(raw2)


def test_failed_download_is_a_hard_error(tmp_path, monkeypatch):
    raw = _setup(tmp_path, monkeypatch, {"auto.csv": None})
    def fail(*a, **k):
        raise OSError("network down")
    monkeypatch.setattr(data, "urlopen", fail)
    with pytest.raises(data.DataError, match=r"Download of auto\.csv failed.*data/raw/auto\.csv"):
        data.download_all(raw)


def test_reference_document_not_required(tmp_path, monkeypatch):
    ref = {"ref": {"file": "note.pdf", "url": "https://example.org/note.pdf", "downloaded": "2026-12-05",
                   "bytes": 3, "sha256": "0" * 64, "required": False}}
    raw = _setup(tmp_path, monkeypatch, {}, manifest_extra=ref)
    data.download_all(raw)                            # absent: fine
    (raw / "note.pdf").write_bytes(b"abc")            # present but different: still an error
    with pytest.raises(data.DataError, match="note.pdf"):
        data.download_all(raw)
