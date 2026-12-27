"""lector.fs: a word is found on the scan through Vision's reading, even where Vision misreads it."""
from lector.fs import sites, xfrac

def line(*words):
    return [(w, (100 * n, 0, 100 * n + 90, 30)) for n, w in enumerate(words)]


def test_sites():
    md = "vnde colligitur quod hoc fit in prima regula, & ſic ſit dictum de modo, fit prædicatio"
    lines = [line("regula,", "&", "fic", "fit", "dictum", "de", "modo,fit", "prædicatio"),   # second line first: no reading order
             line("vnde", "colligitur", "quod", "hoc", "ht", "in", "prima")]                 # Vision reads the fi ligature as h
    got = {(tok, k): box for _, tok, k, box, _ in sites(md, lines)}
    assert got["fit", 0][0] == 400                      # "ht" between matched words is the printed fit
    assert got["ſit", 0][0] == 300 and got["ſic", 0][0] == 200
    assert ("fit", 0) in got and len([1 for _, tok, *_ in sites(md, lines) if tok == "fit"]) == 2   # modo,fit run together
    fx = [f for _, tok, _, box, f in sites(md, lines) if tok == "fit" and box[0] == 600][0]
    assert fx > .6                                      # the f of "modo,fit" sits in the right part of the joined box


def test_xfrac():
    assert xfrac("fit", 0) < xfrac("fit", 1) < xfrac("fit", 2) and abs(xfrac("mmm", 1) - .5) < 1e-9


def test_offsets():
    from lector.fs import offsets
    from lector.adjudicate import toks
    md = "<!-- catchword: fit -->\n*Quod fit,* ſi(vt aiunt)^[⟦M⟧ *Aug.*] ſit."
    for tok, offs in zip(toks(md), offsets(md)):
        assert all(o is None or md[o] == c for c, o in zip(tok, offs)), tok
    flat = [(c, o) for tok, offs in zip(toks(md), offsets(md)) for c, o in zip(tok, offs) if c in "fſ"]
    assert [md[o] for c, o in flat] == ["f", "ſ", "ſ"] and md.index("fit,") == flat[0][1]
