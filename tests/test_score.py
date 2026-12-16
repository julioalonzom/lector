from lector.score import canon, score_page, words

GOLD = "**DUBIUM I.**\n\nUtrum *visio* clara sit^[1. Cf. *Summa*.] possibilis?\n\n<!-- notes: joins-next: para -->\n"


def test_identity_scores_perfect():
    r = score_page(GOLD, GOLD, False)
    assert r["md_cer"] == 0 and r["edits"] == 0 and r["wer"] == 0


def test_markup_parse():
    ws = words(canon(GOLD))
    assert [w[0] for w in ws if w[2]] == ["DUBIUM", "I."]                  # bold heading
    assert [w[0] for w in ws if w[1] and w[3] is None] == ["visio"]       # body italic
    assert [w[0] for w in ws if w[3] is not None] == ["1.", "Cf.", "Summa."]    # footnote words


def test_lost_italics_cost_edits():
    r = score_page(GOLD, GOLD.replace("*visio*", "visio"), False)
    assert r["md_cer"] > 0 and r["edits"] == 1


def test_patch(tmp_path):
    from lector.cli import patch
    (tmp_path / "pg-1.md").write_text("Ecclesia pracnuntiata est regnum potestatis.\n")
    (tmp_path / "fixes.txt").write_text("## pg-1.md\npracnuntiata => praenuntiata\nregnum potestatis => *regnum potestatis*\nest. => est.\\n\\nX\nnope => x\n")
    done, failed = patch(tmp_path, tmp_path / "fixes.txt")
    assert done == 2 and len(failed) == 2
    assert (tmp_path / "pg-1.md").read_text() == "Ecclesia praenuntiata est *regnum potestatis*.\n"


def test_rubric_role_is_metadata_in_scores_and_note_recall():
    gold = 'Corpus^[⟦M⟧⟦R⟧ Summa.] est.'
    old = 'Corpus^[⟦M⟧ Summa.] est.'
    result = score_page(gold, old)
    assert result['found']['marg'] == [1, 1]
    assert result['md_cer'] == 0
    assert result['wer'] == 0


def test_training_target_is_kind_blind_but_keeps_font_and_marginal_count():
    from lector.pages import miscounted, target
    raw = 'Corpus^[⟦M⟧⟦R⟧ *Summa.*] est.^[⟦M⟧ Aug.]\n\n<!-- notes: margins: 2; footnotes: 0 -->'
    text = target(raw, 'alvarez')
    assert text == 'Corpus^[⟦M⟧ *Summa.*] est.^[⟦M⟧ Aug.]\n'
    assert not miscounted(raw, text)


def test_diplomatic_target_keeps_long_s_normalized_drops_it(monkeypatch):
    from lector.pages import SPLIT, target
    from lector.prompts import page
    monkeypatch.setitem(SPLIT, 'franzelin', ('modern', 'train', 'normalized'))   # out of training since ft7
    assert target('Corpus eſt.', 'alvarez') == 'Corpus eſt.\n'
    assert target('Corpus eſt.', 'franzelin') == 'Corpus est.\n'
    assert 'ſ' in page('diplomatic')


def test_page_prompt_is_kind_blind():
    from lector.prompts import page
    assert '⟦R⟧' not in page()
    assert '^[⟦M⟧ text] at the end of the body line' in page()


def test_explicit_rubric_editor_attachment_is_excluded_from_training_and_scores():
    from lector.pages import EMENDED, target
    source = "Corpus^[⟦M⟧⟦R⟧ *Gratia gratis data.*]^[⟦R-NOTE⟧ Editor's note: the print reads graiis; read gratis.] est."
    printed = 'Corpus^[⟦M⟧ *Gratia graiis data.*] est.'   # the print's reading restored, the note dropped
    assert target(source, 'alvarez') == printed + '\n'
    assert EMENDED.search(source)
    result = score_page(target(source, 'alvarez'), printed)
    assert result['md_cer'] == 0
    assert result['wer'] == 0
    assert result['found']['marg'] == [1, 1]


def test_restore_undoes_contract_emendations_only():
    from lector.pages import restore
    md, ok = restore("vbi Semipelagianorum^[Editor's note: the print reads Semipelagianornm; read Semipelagianorum.] et")
    assert ok and md.startswith("vbi Semipelagianornm^[")
    assert restore("ad Thimot. 7.^[Editor's note: the print reads ad Thimot. 7.; the quotation is from 2 Timothy.]")[1]
    assert not restore("humanae^[Editor's note: the print reads humamae.]")[1]   # body emended, form not restorable


def test_marginal_anchor_is_not_scored_but_skips_are():
    from lector.score import score_page
    g = "Prima pars textus^[⟦M⟧ Nota.] et altera pars."
    assert score_page(g, "Prima pars textus et altera pars.^[⟦M⟧ Nota.]")["md_cer"] == 0
    body = " ".join(f"w{i}" for i in range(80))
    r = score_page(body, " ".join(f"w{i}" for i in range(40)) + " " + " ".join(f"w{i}" for i in range(75, 80)))
    assert r["omit_max"] == 35 and r["insert_max"] == 0


def test_fs_confusion_both_directions():
    from lector.score import score_page, summarize
    gold = "Hoc ſit fine dubio, et fiunt ſigna iuſta.\n"
    pred = "Hoc fit ſine dubio, et ſiunt ſigna iusta.\n"
    s = summarize([score_page(gold, pred)])["fs"]
    assert s["s_as_f"] == 1 and s["f_as_s"] == 2          # ſit->fit; fine->ſine, fiunt->ſiunt
    assert s["long_s_as_s"] == 1 and s["long_s_n"] == 3   # iuſta->iusta
    # the reader wrote 3 ſ (ſine, ſiunt, ſigna), 1 of them right; the gold has 3, 1 of them found
    assert abs(s["long_s_precision"] - 1 / 3) < 1e-9 and abs(s["long_s_recall"] - 1 / 3) < 1e-9 and abs(s["long_s_f1"] - 1 / 3) < 1e-9
    assert score_page(gold, pred, folded=True)["old"] and not score_page("Hoc sit.", "Hoc sit.")["old"]   # old print survives --fold
    # --fold folds ſ for md_cer only: every recorded eval is folded and must still carry the long-s figures
    assert summarize([score_page(gold, pred, folded=True)])["fs"] == s


def test_multiple_marginal_notes_per_paragraph_counted_accurately():
    gold = "Prima pars^[⟦M⟧ Nota una.] et secunda pars^[⟦M⟧ Nota dua.] finis.\n"
    pred_one = "Prima pars et secunda pars finis.^[⟦M⟧ Nota una.]\n"
    pred_two = "Prima pars et secunda pars finis.^[⟦M⟧ Nota una.]^[⟦M⟧ Nota dua.]\n"
    r1 = score_page(gold, pred_one)
    r2 = score_page(gold, pred_two)
    assert r1["notes_gold"] == 2 and r1["notes_pred"] == 1 and r1["notes_anchored"] == 1
    assert r2["notes_gold"] == 2 and r2["notes_pred"] == 2 and r2["notes_anchored"] == 2


def test_leonine_strips_end_zone_markers_cleanly():
    from lector.pages import target
    raw = "<<<THOMAS>>>\nTextus[α] hic.\n<<<END THOMAS>>>\n<<<APPARATUS>>>\nα) *nota* cod.\n<<<END APPARATUS>>>\n<<<CAIETANUS>>>\nCommentum.\n<<<END CAIETANUS>>>\n"
    out = target(raw, "leonine-summa-t05")
    assert "<<<" not in out
    assert "Textus^[α) *nota* cod.] hic." in out
    assert "Commentum." in out


def test_leonine_keeps_every_apparatus_entry():
    """leonine-summa-t08 pg-200, 2026-12-13: a Latin-letter key (`s)`) was dropped with its printed text, and the
    letters restart per article, so a second `α)` replaced the first."""
    from lector.pages import target
    raw = ("<<<THOMAS>>>\ndesperat[s] de[α] curatione.\n<<<END THOMAS>>>\n<<<APPARATUS>>>\ns) desperat. – *desperaret* A.\n"
           "α) de. – *om.* B.\n<<<END APPARATUS>>>\n<<<CAIETANUS>>>\nCommentum.\n<<<END CAIETANUS>>>\n<<<THOMAS>>>\n"
           "propriam[α] bonitati.\n<<<END THOMAS>>>\n<<<APPARATUS>>>\nα) propriam. – *proprie* C.\n<<<END APPARATUS>>>\n")
    out = target(raw, "leonine-summa-t08")
    assert "desperat^[s) desperat. – *desperaret* A.] de^[α) de. – *om.* B.] curatione." in out
    assert "propriam^[α) propriam. – *proprie* C.] bonitati." in out
    assert "curatione.\n\nCommentum.\n\npropriam" in out   # zones are separate blocks


def test_e2e_gold_pages_and_pins_never_train():
    from lector.pages import HELD, TEST_STEMS, cap
    assert "pg-595" in HELD["alvarez"] and "pg-012" in HELD["soto-de-natura-et-gratia"]
    assert not HELD["alvarez"] & TEST_STEMS["alvarez"]
    assert cap("leonine-summa-t08") == 100 and cap("alvarez") > 10000
