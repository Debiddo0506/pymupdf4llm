import pymupdf
import pymupdf4llm.ocr.exec_ocr_interface as eoi


def _fake_ocr_pdf_bytes(words_with_x0_x1):
    """Build a synthetic 1-line OCR PDF containing multiple spaced words."""
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=40)
    for x0, word in words_with_x0_x1:
        page.insert_text((x0, 28), word, fontsize=20)
    return doc.tobytes()


def test_exec_ocr_detection_stamps_per_word_geometry(monkeypatch):
    # Render a dark band onto a blank page so get_pixmap finds non-empty pixels.
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=200)
    page.draw_rect(pymupdf.Rect(50, 40, 550, 80), fill=(0, 0, 0))

    ocr_bytes = _fake_ocr_pdf_bytes([(10, "BUTCHER"), (220, "SHOP")])
    seen_languages = []

    def fake_pdfocr_tobytes(self, language="eng", tessdata=None, options=None):
        seen_languages.append(language)
        return ocr_bytes

    monkeypatch.setattr(eoi, "TESSDATA", ".")
    monkeypatch.setattr(pymupdf.Pixmap, "pdfocr_tobytes", fake_pdfocr_tobytes)

    def det_only(img):
        # Single horizontal detection box covering roughly x=[50, 550], y=[40, 80] in pix coords.
        h, w = img.shape[:2]
        x0, y0 = int(w * 50 / 600), int(h * 40 / 200)
        x1, y1 = int(w * 550 / 600), int(h * 80 / 200)
        box = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        return [(box, 1.0)]

    eoi.exec_ocr_detection(page, det_only, dpi=150, language="deu")

    assert seen_languages == ["deu"]
    words = page.get_text("words")
    extracted = [(w[4], w[0], w[1], w[2], w[3]) for w in words]
    texts = [item[0] for item in extracted]
    assert texts == ["BUTCHER", "SHOP"]

    # Both words stay on the same line baseline without staircase drift or oversized height.
    _, ax0, ay0, ax1, ay1 = extracted[0]
    _, bx0, by0, bx1, by1 = extracted[1]
    assert abs(ay0 - by0) < 2.0
    assert abs(ay1 - by1) < 2.0
    assert (ay1 - ay0) <= 45.0
    assert bx0 - ax1 > 40.0  # gap preserved between BUTCHER and SHOP
