from PIL import Image, ImageDraw

from lector.prompts import unloop
from lector.vlm import blank


def test_unloop_collapses_runaway_repeats_only():
    assert unloop("De rebus quae in hac parte, quae in hac parte, quae in hac parte, x") == "De rebus quae in hac parte, x"
    assert unloop("ibi, ibi, ibi") == "ibi, ibi, ibi"      # short repeats are text, not a loop
    assert unloop("et sic de aliis. et sic de aliis.") == "et sic de aliis. et sic de aliis."
    assert unloop("a\n| 1. | 2. | 3. |\nb") == "a\nb"


def test_blank_page_is_skipped_but_print_is_not():
    page = Image.new("L", (400, 600), 235)
    assert blank(page)
    ImageDraw.Draw(page).rectangle((40, 40, 360, 120), fill=0)
    assert not blank(page)


def test_found_by_kind():
    from lector.score import found
    gold = "Body^[1. Foot note text here.] more^[⟦M⟧ Aug. de Trin. lib. 3.]\n\n⟦CONTINUED-NOTE⟧ tionem licitam extra casum necessitatis ordinis"
    pred = "Body^[1. Foot note text hare.] more\n\ntionem licitam extra casum necessitatis ordinis"
    assert found(gold, pred) == {"foot": [1, 1], "marg": [0, 1], "cont": [1, 1]}


def test_miscounted_notes():
    from lector.pages import miscounted
    raw = "a^[⟦M⟧ x] b^[1. y]\n<!-- notes: footnotes: 1; margins: 2 -->"
    assert miscounted(raw, raw)
    assert not miscounted(raw.replace("margins: 2", "margins: 1"), raw)
