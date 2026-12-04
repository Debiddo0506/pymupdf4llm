import inspect

import pymupdf
import pymupdf4llm


def test_layout_to_markdown_forwards_ignore_alpha():
    if not getattr(pymupdf4llm, "_use_layout", False):
        return

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "VISIBLE TEXT LINE ONE")
    page.insert_text((72, 84), "HIDDEN PROMPT INJECTION", fill_opacity=0)
    page.insert_text((72, 96), "VISIBLE TEXT LINE TWO")

    md_default = pymupdf4llm.to_markdown(doc)
    md_keep = pymupdf4llm.to_markdown(doc, ignore_alpha=False)
    md_ignore = pymupdf4llm.to_markdown(doc, ignore_alpha=True)

    assert "VISIBLE TEXT LINE ONE" in md_ignore
    assert "VISIBLE TEXT LINE TWO" in md_ignore
    assert "HIDDEN PROMPT INJECTION" in md_default
    assert "HIDDEN PROMPT INJECTION" in md_keep
    assert "HIDDEN PROMPT INJECTION" not in md_ignore


def test_pymupdf_rag_ignore_alpha_docstring_matches_default():
    rag = pymupdf4llm.helpers.pymupdf_rag
    sig = inspect.signature(rag.to_markdown)
    assert sig.parameters["ignore_alpha"].default is False
    assert "ignore_alpha: (bool, False)" in (rag.to_markdown.__doc__ or "")
