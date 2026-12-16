"""Page-reader prompts and the output guard, shared by the cloud trainer (cloud/vlm.py) and local inference (lector.vlm).

The mode sentence tells the reader which convention a target follows. Diplomatic works copy the print;
normalized works (house-style page files) expand ligatures and contractions. Inference always asks for
diplomatic.
"""
import re

PAGE = ("Transcribe this printed page as a Markdown page file. One paragraph per block; *italic* and "
        "**bold** as printed; headings as whole-bold lines; footnotes as ^[text] right after their anchor; "
        "every printed marginal note, whatever it says, as ^[⟦M⟧ text] at the end of the body line beside the "
        "note's first line, keeping the print's font and words; a footnote continued from the "
        "previous page as a last block starting ⟦CONTINUED-NOTE⟧; never leave out a note; "
        "omit running heads, page numbers and line numbers.")
MODE = {
    "diplomatic": " Copy the print: keep its spelling, long s (ſ), æ/œ, &, accents, u/v, i/j and abbreviation marks.",
    "normalized": " Normalize: expand ligatures and printer's contractions.",
}
LINE = "Transcribe this line of print exactly, long s (ſ) included."


def page(mode="diplomatic"):
    return PAGE + MODE[mode]


def unloop(text):
    """Collapse a degenerate repetition loop (a chunk of 12+ characters repeated 3+ times in a row) to one copy,
    and drop table rows."""
    text = re.sub(r"^\|.*$\n?", "", text, flags=re.M)   # Markdown tables: not in the dialect, and where counting rows loop
    return re.sub(r"(.{12,1500}?)\1{2,}", r"\1", text, flags=re.S)
