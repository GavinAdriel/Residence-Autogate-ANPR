"""fast-plate-ocr plate-reading engine for the ANPR Autogate System.

:class:`FastPlateOcrEngine` wraps a `fast-plate-ocr`_ ONNX recognizer and
structurally satisfies the ``OcrEngine`` Protocol in ``anpr.core.interfaces``.
It is the single I/O adapter that turns a cropped plate region into the pure
:class:`~anpr.core.models.OcrResult` value object the rest of the pipeline
consumes, so no downstream component depends on fast-plate-ocr directly
(Requirement 14.4).

The model is plate-specific: it reads a whole plate crop in one pass into fixed
character slots, so it learns the plate layout and is far less prone to
confusions such as a leading ``B`` read as ``8``.

Offline by default: the model is loaded from local files (``ocr.model_path`` /
``ocr.plate_config_path``) and is never downloaded from the model hub at
runtime.

Reading (Requirement 3.2):

* ``text`` is the recognized plate with padding removed, uppercased, with
  trailing expiry-date digits trimmed (:func:`fit_plate_format`), bounded to
  **1 to 9 alphanumeric characters** (:func:`bound_plate_text`); or ``None``
  when nothing was read.
* ``confidence`` is the **lowest** per-character probability over the plate's
  characters, clamped to ``0.0``..``1.0``, so one doubtful character makes the
  whole read low-confidence and routes it to the guard (Req 3.4).

Timeout (Requirement 3.5): the Detection_Pipeline, not this wrapper, enforces
the OCR processing timeout; ``timed_out`` is always ``False`` here.

The recognizer factory is injectable so the parsing logic can be exercised in
tests without the model or the onnxruntime dependency.

.. _fast-plate-ocr: https://github.com/ankandrew/fast-plate-ocr
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Callable, Optional

from anpr.core.models import OcrResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Bounds (design OCR_Engine section, Req 3.2)
# ---------------------------------------------------------------------------

# Confidence is always constrained to the inclusive range 0.0..1.0 (Req 3.2).
MIN_CONFIDENCE = 0.0
MAX_CONFIDENCE = 1.0

# A candidate plate string is bounded to 1..9 alphanumeric characters: the
# Indonesian_Plate_Format's 2-letter area code + 4-digit number + 3-letter
# suffix sum to at most 9 characters (Req 3.2).
MAX_PLATE_CHARS = 9

# Characters kept from a raw OCR reading: ASCII letters and digits only.
_NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9]")

# The OcrResult returned when a crop yields no readable text (Req 3.2/3.3).
_NO_READABLE_TEXT = OcrResult(text=None, confidence=MIN_CONFIDENCE, timed_out=False)

# Indonesian_Plate_Format: 1-2 letter area code, 1-4 digit number, 1-3 letter
# suffix (Req 4.4), optionally followed by trailing digits only -- the expiry
# date (e.g. ``08.27``) printed under the plate number.
_PLATE_WITH_DATE_RE = re.compile(r"([A-Z]{1,2}[0-9]{1,4}[A-Z]{1,3})[0-9]*")

# Factory signature: (model_path, plate_config_path) -> recognizer exposing
# ``run_one(image, return_confidence=True)`` and a ``config.image_color_mode``.
RecognizerFactory = Callable[[str, str], Any]


# ---------------------------------------------------------------------------
# Text / confidence helpers
# ---------------------------------------------------------------------------


def clamp_confidence(confidence: Any) -> float:
    """Clamp/validate a recognition confidence into the inclusive [0,1] range.

    A ``None`` or non-numeric confidence collapses to ``0.0`` so a malformed
    result can never produce an out-of-range confidence (Req 3.2).
    """
    if confidence is None or isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return MIN_CONFIDENCE
    return float(min(MAX_CONFIDENCE, max(MIN_CONFIDENCE, confidence)))


def bound_plate_text(raw_text: Optional[str]) -> Optional[str]:
    """Reduce a raw OCR reading to a bounded 1-9 alphanumeric candidate.

    Drops every non-alphanumeric character, uppercases the survivors, and caps
    the result at :data:`MAX_PLATE_CHARS` characters (Req 3.2). Returns ``None``
    when nothing alphanumeric remains, signalling "no readable text".
    """
    if not raw_text:
        return None
    cleaned = _NON_ALNUM_RE.sub("", raw_text).upper()
    if not cleaned:
        return None
    return cleaned[:MAX_PLATE_CHARS]


def fit_plate_format(raw_text: Optional[str]) -> Optional[str]:
    """Return the plate with trailing expiry-date digits removed, or None.

    Trim only, and only trailing digits: ``B4084BPN0827`` -> ``B4084BPN``.
    Characters are never substituted and nothing is dropped from the front or
    middle, so a misread (``88084BPN``, ``B8O84BPN``) yields None and stays
    format-invalid for the guard to review instead of becoming a wrong but
    valid-looking plate. A read that already matches the format is returned
    unchanged.
    """
    if not raw_text:
        return None
    text = _NON_ALNUM_RE.sub("", raw_text).upper()
    match = _PLATE_WITH_DATE_RE.fullmatch(text)
    return match.group(1) if match else None


def _min_char_confidence(char_probs: Any, plate_len: int) -> float:
    """Lowest probability over the plate's own slots (padding slots ignored)."""
    if char_probs is None or plate_len <= 0:
        return MIN_CONFIDENCE
    try:
        probs = [float(p) for p in list(char_probs)[:plate_len]]
    except (TypeError, ValueError):
        return MIN_CONFIDENCE
    return clamp_confidence(min(probs)) if probs else MIN_CONFIDENCE


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


def _default_recognizer_factory(model_path: str, plate_config_path: str) -> Any:
    """Build a CPU ONNX ``LicensePlateRecognizer`` from local files.

    Imported lazily so the package stays importable before the fast-plate-ocr /
    onnxruntime dependencies are installed (guarded-import pattern).
    """
    from fast_plate_ocr import LicensePlateRecognizer  # heavy dependency

    return LicensePlateRecognizer(
        onnx_model_path=model_path,
        plate_config_path=plate_config_path,
        device="cpu",
    )


class FastPlateOcrEngine:
    """fast-plate-ocr plate reader (structurally an ``OcrEngine``).

    Parameters
    ----------
    model_path, plate_config_path:
        Local ONNX model and its plate config YAML.
    recognizer_factory:
        Injectable factory so the parsing logic is testable without the model.
    """

    def __init__(
        self,
        model_path: str,
        plate_config_path: str,
        *,
        recognizer_factory: RecognizerFactory = _default_recognizer_factory,
    ) -> None:
        self._model_path = str(model_path)
        self._plate_config_path = str(plate_config_path)
        self._factory = recognizer_factory
        self._recognizer: Any = None

    def load(self) -> None:
        """Load the model now, so a missing/broken model halts startup.

        Raises ``FileNotFoundError`` when a file is missing, or whatever the
        runtime raises for an unloadable model.
        """
        for path in (self._model_path, self._plate_config_path):
            if not Path(path).is_file():
                raise FileNotFoundError(f"fast-plate-ocr file not found: {path}")
        self._recognizer = self._factory(self._model_path, self._plate_config_path)
        logger.info("Loaded fast-plate-ocr model %s.", self._model_path)

    def read_plate(self, crop: Any) -> OcrResult:
        """Read the plate text from a cropped BGR region (Req 3.2)."""
        if crop is None or getattr(crop, "size", 1) == 0:
            return _NO_READABLE_TEXT
        if self._recognizer is None:
            self.load()

        prediction = self._recognizer.run_one(
            self._to_model_colour(crop), return_confidence=True
        )
        raw_text = getattr(prediction, "plate", None) or ""
        text = fit_plate_format(raw_text) or bound_plate_text(raw_text)
        if text is None:
            return _NO_READABLE_TEXT

        return OcrResult(
            text=text,
            confidence=_min_char_confidence(
                getattr(prediction, "char_probs", None), len(raw_text)
            ),
            timed_out=False,
        )

    def _to_model_colour(self, crop: Any) -> Any:
        """Convert an OpenCV BGR crop to the colour mode the model expects."""
        mode = getattr(getattr(self._recognizer, "config", None), "image_color_mode", "rgb")
        if getattr(crop, "ndim", 0) != 3:
            return crop  # already single-channel
        import cv2  # local import: heavy dependency

        code = cv2.COLOR_BGR2GRAY if mode == "grayscale" else cv2.COLOR_BGR2RGB
        return cv2.cvtColor(crop, code)
