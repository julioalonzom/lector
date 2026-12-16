"""Apple Vision OCR: page image -> lines with per-word boxes (pixel coords, top-left origin)."""
import time

import Quartz
import Vision
from Foundation import NSData, NSURL, NSRange


def ocr(path, langs=("it-IT", "fr-FR"), correction=False, offset=(0, 0)):
    """Return (width, height, lines); line = {text, box, words:[{text, box}]}, box = (x0, y0, x1, y1).
    `path` may be a PIL image (e.g. a column crop); `offset` shifts the boxes back to page coordinates."""
    if hasattr(path, "save"):
        import io
        buf = io.BytesIO()
        path.save(buf, "PNG")
        src = Quartz.CGImageSourceCreateWithData(NSData.dataWithBytes_length_(buf.getvalue(), len(buf.getvalue())), None)
    else:
        src = Quartz.CGImageSourceCreateWithURL(NSURL.fileURLWithPath_(str(path)), None)
    img = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None)
    W, H = Quartz.CGImageGetWidth(img), Quartz.CGImageGetHeight(img)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setUsesLanguageCorrection_(correction)
    req.setRecognitionLanguages_(list(langs))
    req.setMinimumTextHeight_(0.004)
    for attempt in range(4):  # e5rtError 13: the Neural Engine cannot allocate under memory pressure (8 GB); CPU-only is ~1000× slower
        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(img, None)
        ok, err = handler.performRequests_error_([req], None)
        if ok:
            break
        time.sleep(2 * (attempt + 1))
    else:
        raise RuntimeError(f"Vision failed on {path}: {err}")

    def px(bb):  # normalized bottom-left -> pixel top-left
        (x, y), (w, h) = bb.origin, bb.size
        return (x * W + offset[0], (1 - y - h) * H + offset[1], (x + w) * W + offset[0], (1 - y) * H + offset[1])

    lines = []
    for obs in req.results():
        cand = obs.topCandidates_(1)[0]
        text = cand.string()
        words, i = [], 0
        for tok in text.split(" "):
            if tok:
                bb, _ = cand.boundingBoxForRange_error_(NSRange(i, len(tok)), None)
                words.append({"text": tok, "box": px(bb.boundingBox()) if bb else None, "conf": cand.confidence()})
            i += len(tok) + 1
        lines.append({"text": text, "box": px(obs.boundingBox()), "words": words})
    return W, H, lines
