from lector import pages


def test_leak_gate_catches_a_test_page_built_into_train(tmp_path, monkeypatch):
    monkeypatch.setattr(pages, "OUT", tmp_path)
    page = "Auxilia ergo Diuinæ gratiæ sunt in duplici differentia, vt ex communi Scholasticorum sententia constat. " * 3
    other = "Quædam sunt extrinseca, quia videlicet formaliter loquendo, nihil ponunt in libero arbitrio creato. " * 3
    for sp, work, stem, text in [("test", "golden-x", "p1", page), ("train", "x", "pg-1", page.upper()),
                                 ("train", "x", "pg-2", other)]:
        (tmp_path / sp / work).mkdir(parents=True, exist_ok=True)
        (tmp_path / sp / work / f"{stem}.md").write_text(text)
    index = [{"split": "test", "work": "golden-x", "stem": "p1"}, {"split": "train", "work": "x", "stem": "pg-1"},
             {"split": "train", "work": "x", "stem": "pg-2"}]
    assert [(a, b) for a, b, _ in pages.leaks(index)] == [("train/x/pg-1", "golden-x/p1")]


def test_provenance_excludes_self_distilled_works_from_training():
    assert pages.is_self_distilled({"reader": {"name": "lector", "model": "reader-ft4"}})
    assert pages.is_self_distilled({"reader": {"drafts": "FT4 lector-4b-v1 on Modal"}})
    assert not pages.is_self_distilled({"reader": "gemini-3.8-flash batch, thinking low, mediaResolution high"})
    assert not pages.is_self_distilled({"reader": "native gpt-6.1-sol low"})
    assert not pages.is_self_distilled({"reader": {"name": "in-harness vision subagents"}})
    assert not pages.is_self_distilled({})
    # Fail-closed gate for declared works: missing reader and OCR-only (no VLM) are also excluded from train/val.
    assert pages.train_excluded({})
    assert pages.train_excluded({"reader": {"name": "macOS Vision OCR with text-only cleanup"}})
    assert pages.train_excluded({"reader": {"name": "lector", "model": "reader-ft4"}})
    assert not pages.train_excluded({"reader": "gemini-3.8-flash batch, thinking low, mediaResolution high"})
    assert not pages.train_excluded({"reader": {"name": "in-harness vision subagents"}})
