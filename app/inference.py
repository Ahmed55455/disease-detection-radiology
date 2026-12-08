"""Inference layer: checks the uploaded file, then calls Member 1's predict().

No Streamlit here, so a FastAPI API can reuse it later.
"""
import io
import os
import sys
import threading
import urllib.request
from pathlib import Path

from PIL import Image, UnidentifiedImageError

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO_ROOT / "model"))   # works from any folder

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
MAX_BYTES = 10 * 1024 * 1024               # 10 MB
MIN_SIDE = 64                               # pixels; smaller images are not usable


class InvalidImageError(ValueError):
    """Raised with a message that can be shown to the user as is."""


def load_image(filename, data):
    """filename: original file name. data: file bytes. Returns an RGB PIL.Image."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise InvalidImageError(f"File type '{ext or 'none'}' is not allowed. "
                                "Please upload a PNG or JPG image.")
    if len(data) == 0:
        raise InvalidImageError("The file is empty.")
    if len(data) > MAX_BYTES:
        raise InvalidImageError(f"The file is {len(data) / 1024 / 1024:.1f} MB. "
                                "The maximum size is 10 MB.")
    try:
        Image.open(io.BytesIO(data)).verify()       # detects broken files
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise InvalidImageError("The file could not be read as an image. "
                                "It may be damaged or not a real PNG/JPG.")
    if min(image.size) < MIN_SIDE:
        raise InvalidImageError(f"The image is too small ({image.size[0]}x{image.size[1]}). "
                                f"Minimum is {MIN_SIDE}x{MIN_SIDE} pixels.")
    return image.convert("RGB")


CHECKPOINT = REPO_ROOT / "model" / "checkpoints" / "efficientnet_b0_8ep_best.pt"
_download_lock = threading.Lock()


def ensure_checkpoint():
    """Online demo: the model file is not in GitHub, so it is downloaded once from
    MODEL_URL (for example a Hugging Face model repo). On the laptop MODEL_URL is not set
    and the file from Google Drive is used as before."""
    url = os.environ.get("MODEL_URL")
    if not url or CHECKPOINT.exists():
        return
    with _download_lock:
        if CHECKPOINT.exists():                  # another user downloaded it meanwhile
            return
        CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
        part = CHECKPOINT.with_suffix(".part")
        urllib.request.urlretrieve(url, part)
        if part.stat().st_size < 1_000_000:      # an error page, not the model
            part.unlink()
            raise RuntimeError("The model file could not be downloaded. Check MODEL_URL.")
        part.replace(CHECKPOINT)


def analyze(image):
    """Run the model. Always returns the same keys, even with an older predict()."""
    ensure_checkpoint()
    from predict import predict          # imported here: loads PyTorch only when needed
    res = predict(image)
    probs = res["probabilities"]
    res.setdefault("confidence", probs[res["class"]])
    res.setdefault("model_name", "unknown")
    res.setdefault("warnings", [])
    return res


# ---- Explanation assistant (Member 1's model/explain.py) -----------------------
# "template" works offline everywhere. "ollama" needs Ollama on that computer.
EXPLAIN_BACKEND = os.environ.get("EXPLAIN_BACKEND", "template")


def result_from_case(case):
    """Rebuild the predict()-style result of a stored case (no heatmap needed)."""
    import db
    probs = {cls: case[col] for cls, col in db.PROB_COLUMNS.items()}
    return {"class": case["predicted_class"], "confidence": case["confidence"],
            "probabilities": probs, "model_name": case.get("model_name") or "unknown",
            "warnings": db.warnings_list(case)}


def explain_result(res):
    """Plain-language summary of one result (English)."""
    from explain import explain
    return explain(res)


def ask_result(res, question):
    """Answer a question about one result. Returns {"answer": str, "source": str}.
    Diagnosis and treatment questions are refused by explain.py."""
    from explain import ask
    return ask(res, question, backend=EXPLAIN_BACKEND)


def make_report(image, heatmap, res, case=None, fmt="pdf"):
    """Printable one-page report (bytes). fmt: 'pdf' or 'png'. See report.py."""
    import db
    from report import build_report
    try:
        text = explain_result(res)
    except Exception:
        text = ""
    return build_report(image, heatmap, res, db.urgency_score(res["probabilities"]), text, case, fmt)
