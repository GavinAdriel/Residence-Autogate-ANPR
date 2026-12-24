"""Detection pipeline: the ingest -> decision loop of the ANPR Autogate System.

:class:`DetectionPipeline` drives the whole ingest-to-decision flow at the
configured frame rate. It is the orchestration seam that wires together the
thin :class:`~anpr.core.interfaces.VideoSource`, the ``VehicleDetector``, the
``OcrEngine``, the ``PlateNormalizer`` and the ``AccessController`` -- depending
only on their Protocol interfaces so mock and field implementations stay
structurally interchangeable and are selected purely by configuration in the
composition root (Requirement 14.4).

Responsibilities implemented here (task 12.2):

* **Frame-rate throttling** -- limit ingestion to the configured target frame
  rate between 1 and 60 fps (Req 1.1).
* **Connect with retry** -- open the source, and on a
  :class:`~anpr.pipeline.video_source.SourceUnavailable` failure log the
  offending source and retry at the configurable 1-60 s reconnect interval
  (Req 1.4).
* **Reconnect on interruption / inactivity** -- when a connected source stops
  yielding frames, or no new frame arrives within the configurable 1-30 s
  inactivity timeout, treat the source as a connection failure and reconnect
  using the same log-and-retry behavior (Req 1.5, 1.6).
* **One crop per retained box** -- crop exactly one vehicle/plate region for
  each retained detection box and pass each crop to the OCR engine (Req 3.1).
* **OCR gating** -- on no readable text or an OCR timeout, record an OCR
  failure, retain the crop, and surface the event for manual entry (Req 3.3,
  3.5); mark a reading whose confidence is strictly below the OCR threshold
  (default 0.70) as low-confidence and surface it for manual confirmation
  (Req 3.4).
* **Format gating** -- when normalization marks a plate format-invalid, surface
  the raw text together with the rejection reason for manual confirmation
  (Req 4.5).
* **Per-track deduplication** -- collapse the many per-frame detections of one
  vehicle (keyed by the tracker's ``track_id``) into a single logged event. A
  resident is logged once on its first confident DB match, after which the track
  is marked resolved and every later frame is skipped *before* OCR. A guest is
  never auto-logged: it is surfaced to the guard once with its best read and its
  single row is written by the guard's entry-permit action. State is held in a
  :class:`~anpr.pipeline.track_aggregator.TrackAggregator` and tracks absent for
  longer than ``pipeline.track_staleness_frames`` are evicted.
* **Routing** -- route a format-valid, confident detection directly through the
  ``AccessController``'s match-and-log, passing the direction derived from this
  pipeline's camera id (Req 5.1).
* **Event assembly** -- build a :class:`~anpr.core.models.DetectionEvent`
  accumulating the detection and OCR confidences and the end-to-end processing
  latency (frame acquisition -> access decision) (design Event flow, Req 15.1).

Testability: the monotonic clock, the wall-clock, the ``sleep`` function, and
the OCR-timeout invoker are all injectable, so throttling, the reconnect
interval, the inactivity timeout, and OCR-timeout handling can be exercised
deterministically with a fake clock and a mock :class:`VideoSource` without any
real camera, model, or wall-clock delay. Events surfaced for manual handling are
exposed both via an injectable callback and via the
:attr:`DetectionPipeline.manual_review_queue`, so the Guard_Dashboard task can
consume them (Req 3.3, 3.4, 3.5, 4.5).

See .kiro/specs/anpr-autogate-system/design.md (DetectionPipeline section) and
requirements.md (Requirements 1, 3) for the authoritative acceptance criteria.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Optional

from anpr.core.access_controller import AccessController
from anpr.core.interfaces import (
    OcrEngine,
    VehicleDetector,
    VideoSource,
)
from anpr.core.models import (
    BoundingBox,
    Classification,
    Detection,
    DetectionEvent,
    DirectionOutcome,
    OcrResult,
)
from anpr.core.normalizer import PlateNormalizer
from anpr.pipeline.track_aggregator import (
    DEFAULT_STALENESS_FRAMES,
    GuestRead,
    TrackAggregator,
)
from anpr.pipeline.video_source import SourceUnavailable

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults and bounds (design Configuration schema)
# ---------------------------------------------------------------------------

# Target frame rate is configurable in the inclusive range 1..60 fps (Req 1.1).
DEFAULT_TARGET_FPS = 15
MIN_TARGET_FPS = 1
MAX_TARGET_FPS = 60

# Reconnect interval is configurable in the inclusive range 1..60 s (Req 1.4/1.5).
DEFAULT_RECONNECT_INTERVAL_S = 5.0
MIN_RECONNECT_INTERVAL_S = 1.0
MAX_RECONNECT_INTERVAL_S = 60.0

# Inactivity timeout is configurable in the inclusive range 1..30 s (Req 1.6).
DEFAULT_INACTIVITY_TIMEOUT_S = 10.0
MIN_INACTIVITY_TIMEOUT_S = 1.0
MAX_INACTIVITY_TIMEOUT_S = 30.0

# OCR confidence threshold is configurable in the inclusive range 0..1,
# defaulting to 0.70 (Req 3.4).
DEFAULT_OCR_CONFIDENCE_THRESHOLD = 0.70
MIN_OCR_CONFIDENCE_THRESHOLD = 0.0
MAX_OCR_CONFIDENCE_THRESHOLD = 1.0

# OCR processing timeout, defaulting to 2000 ms (Req 3.5).
DEFAULT_OCR_TIMEOUT_MS = 2000

# Dual-camera reconciliation window (seconds). An OUTBOUND read of a plate whose
# INBOUND entry was authorized within this window is treated as the SAME pass
# (both cameras glimpsing one entry) and is NOT auto-exited, so one physical
# pass is not double-logged (dual-camera-exit-correlation Req 6.2, 6.3). A
# genuine later exit (outside the window) correlates normally (Req 6.4).
DEFAULT_RECONCILIATION_WINDOW_S = 3.0

# Margin added around a detection box before OCR, as a fraction of the box size
# per side, so edge characters are not clipped (config: pipeline.crop_padding_ratio).
DEFAULT_CROP_PADDING_RATIO = 0.10

# OCR trigger line as a fraction of frame height (config:
# pipeline.ocr_min_y_ratio). OCR only runs once a vehicle's box centre is at or
# below this line; 0 disables the gate (OCR on every detection).
DEFAULT_OCR_MIN_Y_RATIO = 0.0


# Human-readable reasons attached to events surfaced for manual handling. Kept
# as constants so the Guard_Dashboard task and tests can match them exactly.
# Shown to Indonesian-speaking guards on the dashboard, so they are Indonesian.
REVIEW_OCR_NO_TEXT = "OCR tidak dapat membaca plat; perlu input manual."
REVIEW_OCR_TIMEOUT = "Waktu baca OCR habis; perlu input manual."
REVIEW_OCR_LOW_CONFIDENCE = (
    "Tingkat keyakinan OCR di bawah ambang batas; perlu konfirmasi manual."
)
REVIEW_FORMAT_INVALID = "Format plat tidak valid; perlu konfirmasi manual."


def _clamp(value: float, low: float, high: float) -> float:
    """Clamp ``value`` to the inclusive ``[low, high]`` range."""
    return max(low, min(high, value))


class RecentEntryRegistry:
    """Shared, thread-safe memory of recently authorized INBOUND entries.

    Dual-camera reconciliation: the two camera pipelines run on separate threads
    with separate aggregators, so the OUTBOUND pipeline cannot see the INBOUND
    pipeline's state directly. This registry is the single shared place where an
    authorized entry records "plate P entered at time T"; the OUTBOUND pipeline
    consults it to tell a genuine exit from the brief same-pass window in which
    both cameras glimpse one entering car (Req 6.2, 6.3).

    Times are monotonic seconds supplied by the caller so the registry stays
    clock-injectable and testable. The composition root creates one instance and
    shares it with both pipelines; a single-camera pipeline gets its own private
    instance which is simply never consulted.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, float] = {}

    def record_entry(self, normalized_plate: str, now: float) -> None:
        """Record that ``normalized_plate`` was authorized INBOUND at ``now``."""
        if not normalized_plate:
            return
        with self._lock:
            self._entries[normalized_plate] = now

    def entered_within(
        self, normalized_plate: str, now: float, window_s: float
    ) -> bool:
        """Whether the plate entered within the last ``window_s`` seconds.

        Prunes the plate's record when it is older than the window so the map
        does not grow unbounded; a genuine later exit (outside the window) sees
        no recent entry and correlates normally (Req 6.4).
        """
        if not normalized_plate or window_s <= 0:
            return False
        with self._lock:
            entered_at = self._entries.get(normalized_plate)
            if entered_at is None:
                return False
            if now - entered_at <= window_s:
                return True
            # Stale: forget it so later exits are treated as real.
            del self._entries[normalized_plate]
            return False


def _default_ocr_invoker(engine: OcrEngine, crop: Any, timeout_s: float) -> OcrResult:
    """Invoke ``engine.read_plate`` under a wall-clock timeout (Req 3.5).

    Runs the (potentially slow) OCR read on a daemon worker thread and waits up
    to ``timeout_s`` seconds for it. When the worker does not finish in time, a
    timed-out :class:`OcrResult` is returned so the pipeline records an OCR
    failure and surfaces the event for manual entry; the abandoned worker is a
    daemon so it never blocks shutdown. Injectable so tests can supply a
    deterministic invoker with no real threads or delays.
    """
    holder: dict[str, OcrResult] = {}

    def _target() -> None:
        holder["result"] = engine.read_plate(crop)

    worker = threading.Thread(target=_target, daemon=True)
    worker.start()
    worker.join(timeout_s if timeout_s > 0 else None)
    if worker.is_alive():
        return OcrResult(text=None, confidence=0.0, timed_out=True)
    return holder.get("result", OcrResult(text=None, confidence=0.0, timed_out=True))


class DetectionPipeline:
    """Drives the ingest -> detect -> read -> normalize -> decide loop.

    Parameters
    ----------
    video_source:
        The frame source (webcam or IP camera) behind the ``VideoSource``
        Protocol; the pipeline owns the retry/reconnect loop and the inactivity
        watchdog around it (Req 1.4-1.6).
    detector:
        The vehicle detector wrapping the YOLO26 weights.
    ocr_engine:
        The OCR engine wrapping the fast-plate-ocr plate recognizer.
    normalizer:
        The pure plate normalizer.
    access_controller:
        The access-control orchestrator that classifies, drives the gate, and
        logs the access attempt.
    target_fps, reconnect_interval_s, inactivity_timeout_s,
    ocr_confidence_threshold, ocr_timeout_ms:
        Tuning values (clamped to their valid ranges); normally supplied from
        configuration via :meth:`from_config`.
    on_manual_review:
        Optional callback invoked with each event surfaced for manual handling
        (Req 3.3, 3.4, 3.5, 4.5). Every such event is also appended to
        :attr:`manual_review_queue`.
    on_event:
        Optional callback invoked with every fully assembled
        :class:`DetectionEvent` (surfaced or routed) for the live feed.
    on_error:
        Optional callback invoked with a one-line message describing the
        *current* error (OCR failure, low confidence, invalid plate, DB fault,
        camera/connection fault). Errors are reported only; they are not queued
        for manual review.
    on_db_insert:
        Optional callback invoked with the inserted ``EventRecord`` after the
        access controller writes a row to the event log.
    monotonic, wall_clock, sleep, ocr_invoker:
        Injectable time / sleep / OCR-timeout seams for deterministic testing.
    """

    def __init__(
        self,
        video_source: VideoSource,
        detector: VehicleDetector,
        ocr_engine: OcrEngine,
        normalizer: PlateNormalizer,
        access_controller: AccessController,
        *,
        target_fps: float = DEFAULT_TARGET_FPS,
        reconnect_interval_s: float = DEFAULT_RECONNECT_INTERVAL_S,
        inactivity_timeout_s: float = DEFAULT_INACTIVITY_TIMEOUT_S,
        ocr_confidence_threshold: float = DEFAULT_OCR_CONFIDENCE_THRESHOLD,
        ocr_timeout_ms: float = DEFAULT_OCR_TIMEOUT_MS,
        track_staleness_frames: int = DEFAULT_STALENESS_FRAMES,
        track_aggregator: Optional[TrackAggregator] = None,
        camera_id: Optional[int] = None,
        direction_resolver: Optional[Any] = None,
        reconciliation_window_s: float = DEFAULT_RECONCILIATION_WINDOW_S,
        recent_entry_registry: Optional[RecentEntryRegistry] = None,
        on_manual_review: Optional[Callable[[DetectionEvent], None]] = None,
        on_event: Optional[Callable[[DetectionEvent], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        on_db_insert: Optional[Callable[[Any], None]] = None,
        crop_padding_ratio: float = 0.0,
        ocr_min_y_ratio: float = DEFAULT_OCR_MIN_Y_RATIO,
        monotonic: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        sleep: Callable[[float], None] = time.sleep,
        ocr_invoker: Callable[[OcrEngine, Any, float], OcrResult] = _default_ocr_invoker,
    ) -> None:
        self._source = video_source
        self._detector = detector
        self._ocr = ocr_engine
        self._normalizer = normalizer
        self._access = access_controller

        # Direction comes from the camera (dual-camera-exit-correlation): the
        # resolver maps this pipeline's ``camera_id`` to a DirectionOutcome,
        # stamped on each event and passed to the controller. The composition
        # root always supplies one; ``None`` (direct construction in tests)
        # means no direction and the controller keeps its flat behavior.
        self._camera_id = camera_id
        self._direction_resolver = direction_resolver
        self._reconciliation_window_s = max(0.0, float(reconciliation_window_s))
        # Cross-camera recent-entry memory for reconciliation, shared with the
        # sibling pipeline by the composition root. A private instance (the
        # default) is never consulted in single-camera mode.
        self._recent_entries = recent_entry_registry or RecentEntryRegistry()

        self._target_fps = _clamp(float(target_fps), MIN_TARGET_FPS, MAX_TARGET_FPS)
        self._frame_interval_s = 1.0 / self._target_fps
        self._reconnect_interval_s = _clamp(
            float(reconnect_interval_s), MIN_RECONNECT_INTERVAL_S, MAX_RECONNECT_INTERVAL_S
        )
        self._inactivity_timeout_s = _clamp(
            float(inactivity_timeout_s), MIN_INACTIVITY_TIMEOUT_S, MAX_INACTIVITY_TIMEOUT_S
        )
        self._ocr_confidence_threshold = _clamp(
            float(ocr_confidence_threshold),
            MIN_OCR_CONFIDENCE_THRESHOLD,
            MAX_OCR_CONFIDENCE_THRESHOLD,
        )
        self._ocr_timeout_s = max(0.0, float(ocr_timeout_ms) / 1000.0)

        # Per-track deduplication state (one logged event per vehicle). An
        # injected aggregator is shared with the Guard_Dashboard by the
        # composition root so a guard-granted guest marks its track resolved and
        # is never re-processed; otherwise a private one is created.
        self._tracks = (
            track_aggregator
            if track_aggregator is not None
            else TrackAggregator(staleness_frames=track_staleness_frames)
        )

        self._on_manual_review = on_manual_review
        self._on_event = on_event
        self._on_error = on_error
        self._on_db_insert = on_db_insert
        # Margin (fraction of box size per side) added around the crop that is
        # sent to OCR so edge characters are not clipped. 0 = exact box.
        self._crop_padding_ratio = _clamp(float(crop_padding_ratio), 0.0, 0.5)
        # OCR trigger line (fraction of frame height). A detection whose box
        # centre is above this line is skipped before cropping/OCR.
        self._ocr_min_y_ratio = _clamp(float(ocr_min_y_ratio), 0.0, 1.0)

        self._monotonic = monotonic
        self._wall_clock = wall_clock
        self._sleep = sleep
        self._ocr_invoker = ocr_invoker

        # Loop / connection state.
        self._running = False
        self._connected = False
        self._last_activity: Optional[float] = None
        self._last_cycle: Optional[float] = None

        # Events awaiting a guard decision; retained until the guard resolves
        # them (Req 12.7 -- surfacing side implemented here).
        self.manual_review_queue: Deque[DetectionEvent] = deque()

        # The single surfaced DetectionEvent per guest track_id, kept so a later
        # frame with a better OCR read can refresh the plate shown on the already
        # queued review entry (the guard sees the best read, not the first read).
        self._surfaced_guest_events: dict[int, DetectionEvent] = {}

        # Most recently processed frame + detections, exposed to the
        # Guard_Dashboard live feed via :meth:`latest_feed` (Req 12.1). Written
        # on the pipeline thread and read on the GUI thread, so guarded by a
        # lock; the frame reference is swapped wholesale (cheap under the GIL).
        self._feed_lock = threading.Lock()
        self._latest_frame: Optional[Any] = None
        self._latest_detections: list[Detection] = []

    # ------------------------------------------------------------------
    # Construction from configuration
    # ------------------------------------------------------------------
    @classmethod
    def from_config(
        cls,
        config: Any,
        video_source: VideoSource,
        detector: VehicleDetector,
        ocr_engine: OcrEngine,
        normalizer: PlateNormalizer,
        access_controller: AccessController,
        **overrides: Any,
    ) -> "DetectionPipeline":
        """Build a pipeline from a ``ConfigProvider`` and injected collaborators.

        Reads ``pipeline.target_fps`` (Req 1.1), ``pipeline.reconnect_interval_s``
        (Req 1.4/1.5), ``pipeline.inactivity_timeout_s`` (Req 1.6),
        ``pipeline.reconciliation_window_s``, ``ocr.confidence_threshold``
        (Req 3.4), ``ocr.timeout_ms`` (Req 3.5), and
        ``pipeline.track_staleness_frames`` (the per-track eviction grace
        window), falling back to the documented defaults when a key is absent.
        Any keyword override is forwarded to the constructor (e.g. injectable
        clocks or a shared ``TrackAggregator`` in tests / the composition root).
        """
        return cls(
            video_source,
            detector,
            ocr_engine,
            normalizer,
            access_controller,
            target_fps=_cfg(config, "pipeline.target_fps", DEFAULT_TARGET_FPS),
            reconnect_interval_s=_cfg(
                config, "pipeline.reconnect_interval_s", DEFAULT_RECONNECT_INTERVAL_S
            ),
            inactivity_timeout_s=_cfg(
                config, "pipeline.inactivity_timeout_s", DEFAULT_INACTIVITY_TIMEOUT_S
            ),
            ocr_confidence_threshold=_cfg(
                config, "ocr.confidence_threshold", DEFAULT_OCR_CONFIDENCE_THRESHOLD
            ),
            ocr_timeout_ms=_cfg(config, "ocr.timeout_ms", DEFAULT_OCR_TIMEOUT_MS),
            track_staleness_frames=_cfg(
                config, "pipeline.track_staleness_frames", DEFAULT_STALENESS_FRAMES
            ),
            reconciliation_window_s=_cfg(
                config,
                "pipeline.reconciliation_window_s",
                DEFAULT_RECONCILIATION_WINDOW_S,
            ),
            crop_padding_ratio=_cfg(
                config, "pipeline.crop_padding_ratio", DEFAULT_CROP_PADDING_RATIO
            ),
            ocr_min_y_ratio=_cfg(
                config, "pipeline.ocr_min_y_ratio", DEFAULT_OCR_MIN_Y_RATIO
            ),
            **overrides,
        )

    # ------------------------------------------------------------------
    # Introspection (used by tests and the composition root)
    # ------------------------------------------------------------------
    @property
    def target_fps(self) -> float:
        """Effective (clamped) target frame rate in fps."""
        return self._target_fps

    @property
    def reconnect_interval_s(self) -> float:
        """Effective (clamped) reconnect interval in seconds."""
        return self._reconnect_interval_s

    @property
    def inactivity_timeout_s(self) -> float:
        """Effective (clamped) inactivity timeout in seconds."""
        return self._inactivity_timeout_s

    @property
    def ocr_confidence_threshold(self) -> float:
        """Effective (clamped) OCR confidence threshold in the 0..1 range."""
        return self._ocr_confidence_threshold

    @property
    def track_aggregator(self) -> TrackAggregator:
        """The per-track deduplication state used to log one event per vehicle.

        Exposed so the composition root can share it with the Guard_Dashboard:
        a guard-granted guest marks its track resolved here so the pipeline
        stops re-surfacing and re-processing it.
        """
        return self._tracks

    @property
    def is_running(self) -> bool:
        """Whether the ingest loop is currently running."""
        return self._running

    @property
    def source(self) -> VideoSource:
        """The video source this pipeline ingests from."""
        return self._source

    def latest_feed(self) -> Optional[tuple[Any, list]]:
        """Return the most recent ``(frame, detections)`` for the live feed.

        A thread-safe snapshot consumed by the Guard_Dashboard's frame provider
        (Req 12.1). Returns ``None`` until the first frame has been processed.
        The detections list is copied so the caller can iterate it without
        racing the pipeline thread.
        """
        with self._feed_lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame, list(self._latest_detections)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Run the ingest loop until :meth:`stop` is called.

        Blocks the calling thread, repeatedly running one loop iteration. The
        composition root runs this on a dedicated thread; tests drive
        :meth:`run_once` (or :meth:`process_frame`) directly instead.
        """
        self._running = True
        try:
            while self._running:
                self.run_once()
        finally:
            self._teardown()

    def run(self, max_iterations: int) -> None:
        """Run a bounded number of loop iterations (deterministic for tests)."""
        self._running = True
        try:
            for _ in range(max_iterations):
                if not self._running:
                    break
                self.run_once()
        finally:
            self._teardown()

    def stop(self) -> None:
        """Signal the ingest loop to stop after the current iteration."""
        self._running = False

    def _teardown(self) -> None:
        """Release the source and reset connection state on loop exit."""
        try:
            self._source.close()
        except Exception:  # noqa: BLE001 - closing must never raise
            logger.debug("Ignoring error while closing the video source.", exc_info=True)
        self._connected = False

    # ------------------------------------------------------------------
    # One loop iteration
    # ------------------------------------------------------------------
    def run_once(self) -> list[DetectionEvent]:
        """Run a single ingest iteration and return the events it produced.

        Ensures the source is connected (retrying on failure, Req 1.4), throttles
        to the target frame rate (Req 1.1), reads one frame, applies the
        inactivity / interruption watchdog (Req 1.5, 1.6), and -- when a frame is
        available -- processes it into zero or more :class:`DetectionEvent`.
        """
        self._ensure_connected()
        if not self._running or not self._connected:
            return []

        self._throttle()

        try:
            frame = self._source.read()
        except Exception as exc:  # noqa: BLE001 - a read fault is an interruption
            logger.error(
                "Video source '%s' read failed; treating as interruption: %s",
                self._descriptor(),
                exc,
            )
            self._report_error(f"Gagal membaca kamera ({self._descriptor()}): {exc}")
            self._handle_disconnect("read fault")
            return []

        acquired_at = self._monotonic()

        if frame is None:
            self._handle_no_frame(acquired_at)
            return []

        # A frame arrived: reset the inactivity watchdog and process it.
        self._last_activity = acquired_at
        return self.process_frame(frame, acquired_at)

    # ------------------------------------------------------------------
    # Connection management (Req 1.4, 1.5, 1.6)
    # ------------------------------------------------------------------
    def _ensure_connected(self) -> None:
        """Open the source, retrying on failure at the reconnect interval.

        On a :class:`SourceUnavailable` the offending source is logged and the
        pipeline waits the configurable 1-60 s reconnect interval before
        retrying, until it connects or the pipeline is stopped (Req 1.4).
        """
        while self._running and not self._connected:
            try:
                self._source.open()
            except SourceUnavailable as exc:
                self._report_error(
                    f"Kamera tidak tersedia ({self._descriptor()}): {exc}"
                )
                logger.error(
                    "Failed to open video source '%s'; retrying in %.0f s: %s",
                    self._descriptor(),
                    self._reconnect_interval_s,
                    exc,
                )
                self._sleep(self._reconnect_interval_s)
                continue
            except Exception as exc:  # noqa: BLE001 - any open fault is unavailability
                self._report_error(
                    f"Kamera tidak tersedia ({self._descriptor()}): {exc}"
                )
                logger.error(
                    "Unexpected error opening video source '%s'; retrying in "
                    "%.0f s: %s",
                    self._descriptor(),
                    self._reconnect_interval_s,
                    exc,
                )
                self._sleep(self._reconnect_interval_s)
                continue

            self._connected = True
            now = self._monotonic()
            self._last_activity = now
            # Reset throttle so the first post-connect frame is read promptly.
            self._last_cycle = None
            logger.info("Connected to video source '%s'.", self._descriptor())

    def _handle_no_frame(self, now: float) -> None:
        """Apply the inactivity / interruption watchdog for a missing frame.

        When no frame has arrived for longer than the configurable inactivity
        timeout, the connected source is treated as a connection failure and the
        pipeline reconnects using the same log-and-retry behavior as an initial
        open failure (Req 1.5, 1.6).
        """
        last = self._last_activity if self._last_activity is not None else now
        if now - last >= self._inactivity_timeout_s:
            self._handle_disconnect(
                f"tidak ada gambar selama "
                f"{self._inactivity_timeout_s:.0f} detik"
            )

    def _handle_disconnect(self, reason: str) -> None:
        """Log an interruption, release the source, and mark it disconnected.

        The next :meth:`run_once` will re-enter :meth:`_ensure_connected` and
        reconnect at the configured interval (Req 1.5, 1.6).
        """
        if reason != "read fault":  # a read fault was already reported
            self._report_error(f"Koneksi kamera terputus ({self._descriptor()}): {reason}")
        logger.error(
            "Video source '%s' interrupted (%s); will reconnect in %.0f s.",
            self._descriptor(),
            reason,
            self._reconnect_interval_s,
        )
        try:
            self._source.close()
        except Exception:  # noqa: BLE001 - closing must never raise
            logger.debug("Ignoring error while closing the video source.", exc_info=True)
        self._connected = False
        self._last_activity = None
        self._sleep(self._reconnect_interval_s)

    def _throttle(self) -> None:
        """Sleep as needed to hold ingestion at the target frame rate (Req 1.1)."""
        now = self._monotonic()
        if self._last_cycle is not None:
            elapsed = now - self._last_cycle
            remaining = self._frame_interval_s - elapsed
            if remaining > 0:
                self._sleep(remaining)
        self._last_cycle = self._monotonic()

    # ------------------------------------------------------------------
    # Frame processing (Req 3.1, 3.3, 3.4, 3.5, 4.5, 5.1, 7.x)
    # ------------------------------------------------------------------
    def process_frame(self, frame: Any, acquired_at: float) -> list[DetectionEvent]:
        """Detect, crop, read, normalize, and route one frame.

        Runs the detector, then for each retained detection box crops exactly
        one region (Req 3.1), reads it with the OCR engine under the OCR timeout
        (Req 3.5), and gates the result through OCR-failure / low-confidence /
        format-invalid handling, assembling a :class:`DetectionEvent` per
        detection with accumulated confidences and end-to-end latency. An empty
        frame yields no events (Req 2.3).
        """
        try:
            detections = self._detector.detect(frame)
        except Exception as exc:  # noqa: BLE001 - report, keep the thread alive
            self._report_error(f"Deteksi kendaraan gagal: {exc}")
            return []

        # Publish the frame + detections for the live feed on every processed
        # frame (even with no detections) so the Guard_Dashboard shows a
        # continuous feed, not just detection moments (Req 12.1).
        with self._feed_lock:
            self._latest_frame = frame
            self._latest_detections = list(detections)

        events: list[DetectionEvent] = []
        for detection in detections:
            try:
                processed = self._process_detection(frame, detection, acquired_at)
            except Exception as exc:  # noqa: BLE001 - e.g. DB insert failure
                self._report_error(f"Gagal menyimpan ke database / memproses: {exc}")
                continue
            # A resolved track is skipped before OCR and yields no event.
            if processed is not None:
                events.append(processed)

        # Infer track end: a track absent from this frame's detections for more
        # than the staleness window is forgotten, freeing its state and (for an
        # unresolved guest) discarding its best read so a vehicle that reverses
        # out before the guard permits it leaves no phantom entry.
        active_track_ids = {
            d.track_id for d in detections if d.track_id is not None
        }
        for evicted_id in self._tracks.evict_stale(active_track_ids):
            # Drop any retained surfaced event for a forgotten track so the map
            # does not grow without bound.
            self._surfaced_guest_events.pop(evicted_id, None)
        return events

    def _process_detection(
        self, frame: Any, detection: Detection, acquired_at: float
    ) -> Optional[DetectionEvent]:
        """Process one retained detection into a routed / surfaced event.

        Per-track deduplication (one logged event per vehicle):

        * If the detection's ``track_id`` is already *resolved* (a resident was
          permitted and logged, or a guest was granted by the guard), the
          detection is skipped **before** OCR runs -- "OCR will not read the
          plate anymore" -- and ``None`` is returned.
        * Otherwise a confident, format-valid reading is routed through
          :meth:`AccessController.handle_detection`: a resident match logs one
          record, opens the gate, and marks the track resolved; a guest is kept
          as the track's best read and surfaced to the guard exactly once,
          without any DB write.

        OCR failures, low-confidence reads, and format-invalid plates are
        surfaced for manual handling as before. Detections lacking a
        ``track_id`` (tracker assigned none) are not deduplicated and keep the
        per-detection routing behaviour.
        """
        track_id = detection.track_id

        # Skip-resolved: a resolved track is ignored before any cropping/OCR.
        if track_id is not None:
            if self._tracks.is_resolved(track_id):
                self._tracks.touch(track_id)  # keep it alive while in view
                return None
            # Register the track as seen this frame so it is not evicted while
            # still in view, even across frames that surface for manual review.
            self._tracks.touch(track_id)

        # OCR trigger line: a vehicle still above the line is not read yet, so no
        # crop/OCR work is spent on it. The track stays registered (touched
        # above) and is read once it crosses the line.
        if not self._below_ocr_line(frame, detection.box):
            return None

        event = DetectionEvent(
            timestamp=self._wall_clock(),
            acquired_at=self._wall_clock_from_monotonic(acquired_at),
            box=detection.box,
            detection_confidence=detection.confidence,
            track_id=track_id,
            camera_id=self._camera_id,
        )

        # Req 3.1: crop exactly one region for this box and pass it to the OCR
        # engine. The crop is kept on the event so a surfaced OCR failure retains
        # it for manual entry (Req 3.3).
        crop = self._crop_region(frame, detection.box)
        event.retained_crop = crop  # type: ignore[attr-defined]

        # OCR reads a slightly padded region so characters at the box edge
        # (typically the first letter) are not clipped; the retained crop stays
        # the exact box for manual entry.
        ocr_crop = self._crop_region(
            frame, detection.box, padding=self._crop_padding_ratio
        )
        ocr_result = self._ocr_invoker(self._ocr, ocr_crop, self._ocr_timeout_s)
        event.ocr_text = ocr_result.text
        event.ocr_confidence = ocr_result.confidence
        event.ocr_timed_out = ocr_result.timed_out

        # Req 3.5: an OCR timeout is an OCR failure surfaced for manual entry.
        if ocr_result.timed_out:
            return self._surface(event, acquired_at, REVIEW_OCR_TIMEOUT)

        # Req 3.3: no readable text is an OCR failure surfaced for manual entry;
        # the crop is retained on the event above.
        if ocr_result.text is None:
            return self._surface(event, acquired_at, REVIEW_OCR_NO_TEXT)

        # Normalize the reading. A confidence below the OCR threshold no longer
        # forces manual review on its own: a low-confidence read that still
        # passes the Indonesian plate format validation is classified as
        # Resident / Guest like any other read.
        low_confidence = ocr_result.confidence < self._ocr_confidence_threshold
        normalization = self._normalizer.normalize(ocr_result.text)
        event.normalized_plate = normalization.normalized
        event.is_format_valid = normalization.is_valid
        event.normalization_reason = normalization.reason

        # Req 4.5: a format-invalid plate surfaces the raw text + reason. When
        # the read was also low-confidence, report that as the reason (Req 3.4).
        if not normalization.is_valid:
            if low_confidence:
                return self._surface(event, acquired_at, REVIEW_OCR_LOW_CONFIDENCE)
            reason = normalization.reason or REVIEW_FORMAT_INVALID
            return self._surface(event, acquired_at, reason)

        # A confident, format-valid reading is routed through the access
        # controller's match-and-log. The direction is resolved from this
        # pipeline's camera id and passed to the controller.
        self._finalize_latency(event, acquired_at)
        direction = self._resolve_direction()
        event.direction = direction

        # Dual-detection reconciliation (Req 6.2, 6.3): an OUTBOUND read of a
        # plate that just entered within the reconciliation window is the same
        # physical pass seen by both cameras, not a real exit. Suppress the
        # auto-exit for it and surface nothing; the inbound side already handled
        # the pass.
        if direction is DirectionOutcome.OUTBOUND and self._recent_entries.entered_within(
            event.normalized_plate or "", acquired_at, self._reconciliation_window_s
        ):
            logger.info(
                "Suppressing same-pass OUTBOUND read for plate %r within the "
                "%.1fs reconciliation window.",
                event.normalized_plate,
                self._reconciliation_window_s,
            )
            if track_id is not None:
                # Resolve the track so the receding car is not re-processed.
                self._tracks.mark_resolved(track_id)
            self._emit(event)
            return event

        # With no resolver (direction is None) call with the original
        # one-argument signature so existing collaborators/fakes are unaffected;
        # otherwise pass the resolved direction.
        if direction is None:
            decision = self._access.handle_detection(event)
        else:
            decision = self._access.handle_detection(event, direction)

        # Record an authorized INBOUND entry so the outbound camera can
        # reconcile a same-pass double glimpse (Req 6.3).
        if (
            direction is DirectionOutcome.INBOUND
            and decision.classification is Classification.RESIDENT
        ):
            self._recent_entries.record_entry(
                event.normalized_plate or "", acquired_at
            )

        self._apply_decision(event, decision)
        self._apply_track_outcome(track_id, event, decision)
        self._emit(event)
        return event

    def _resolve_direction(self) -> Optional[DirectionOutcome]:
        """Resolve this pipeline's travel direction from its camera id.

        Returns ``None`` only when no resolver is wired (direct construction in
        tests), so the access controller keeps its flat behavior. Otherwise the
        :class:`CameraDirectionResolver` maps this pipeline's ``camera_id`` to a
        :class:`DirectionOutcome` (INBOUND / OUTBOUND / UNDETERMINED).
        """
        resolver = self._direction_resolver
        if resolver is None:
            return None
        resolve_for_camera = getattr(resolver, "resolve_for_camera", None)
        if callable(resolve_for_camera):
            return resolve_for_camera(self._camera_id)
        return None

    def _apply_track_outcome(
        self, track_id: Optional[int], event: DetectionEvent, decision: Any
    ) -> None:
        """Update per-track dedup state from an access decision.

        * **Resident** (the controller logged one record and requested the
          gate): mark the track resolved so every later frame is skipped before
          OCR -- the resident is logged exactly once per pass.
        * **Guest** (surfaced, not logged): record this read as the track's best
          so far and surface the guest to the guard **once**; the single guest
          row is written later by the guard's entry-permit action. Repeat guest
          frames update only the best read and are not re-surfaced.

        Detections without a ``track_id`` are not deduplicated: the guest is
        surfaced via :meth:`_apply_decision` (as before) and no track state is
        kept.
        """
        if track_id is None:
            return

        classification = getattr(decision, "classification", None)

        if classification is Classification.RESIDENT:
            # Logged + gate requested by the controller: resolve the track.
            self._tracks.mark_resolved(track_id)
            return

        if classification is Classification.GUEST:
            # Keep the best read for the guard pre-fill; stamp the best plate
            # back onto this event so the surfaced entry shows the best read.
            best = self._tracks.observe_guest_read(
                track_id,
                GuestRead(
                    confidence=float(event.ocr_confidence or 0.0),
                    normalized_plate=event.normalized_plate or "",
                    ocr_text=event.ocr_text or "",
                ),
            )
            if best is not None:
                event.normalized_plate = best.normalized_plate

            # Surface the guest to the guard exactly once per track. Later
            # frames of the same guest only refine the best read: re-stamp the
            # already-surfaced event so the queued entry reflects the best read,
            # without re-queuing it.
            if not self._tracks.is_surfaced(track_id):
                self._tracks.mark_surfaced(track_id)
                self._surfaced_guest_events[track_id] = event
                self._surface_to_guard(
                    event, getattr(decision, "reason", None)
                )
            else:
                surfaced = self._surfaced_guest_events.get(track_id)
                if surfaced is not None and best is not None:
                    surfaced.normalized_plate = best.normalized_plate

    # ------------------------------------------------------------------
    # Surfacing / emitting
    # ------------------------------------------------------------------
    def _surface(
        self, event: DetectionEvent, acquired_at: float, reason: str
    ) -> DetectionEvent:
        """Mark an event for manual handling and surface it (Req 3.3-4.5).

        Finalizes the end-to-end latency, flags the event for the manual-review
        queue, appends it, notifies the optional callback, and emits it on the
        general event sink. Returns the same event for convenience.
        """
        self._finalize_latency(event, acquired_at)
        event.needs_manual_review = True
        event.manual_review_reason = reason
        # Read errors are reported as the current error message only; they are
        # not retained on the manual-review queue.
        self._report_error(reason, event)
        self._emit(event)
        return event

    def _report_error(
        self, message: str, event: Optional[DetectionEvent] = None
    ) -> None:
        """Log and report the current error to the optional ``on_error`` sink."""
        plate = (event.normalized_plate or event.ocr_text) if event is not None else None
        text = f"{message} (plat: {plate})" if plate else message
        logger.error("Current error: %s", text)
        if self._on_error is not None:
            try:
                self._on_error(text)
            except Exception:  # noqa: BLE001 - a sink fault must not stop the pipeline
                logger.debug("on_error callback failed.", exc_info=True)

    def _report_db_insert(self, record: Any) -> None:
        """Notify the optional ``on_db_insert`` sink that a row was inserted."""
        logger.info(
            "DB insert OK: Log_ID=%s plate=%r classification=%s direction=%s",
            getattr(record, "log_id", None),
            getattr(record, "normalized_plate", ""),
            getattr(getattr(record, "classification", None), "value", None),
            getattr(getattr(record, "direction", None), "value", None),
        )
        if self._on_db_insert is not None:
            try:
                self._on_db_insert(record)
            except Exception:  # noqa: BLE001 - a sink fault must not stop the pipeline
                logger.debug("on_db_insert callback failed.", exc_info=True)

    def _apply_decision(self, event: DetectionEvent, decision: Any) -> None:
        """Reflect an ``AccessDecision`` onto the event's review flags.

        Mirrors a surfaced decision onto the pipeline's manual-review queue so
        the Guard_Dashboard sees a single, unified stream of events needing
        attention. A **tracked guest** is surfaced exactly once per track by
        :meth:`_apply_track_outcome` (which owns the dedup state), so this method
        skips the guest-surfacing for a tracked guest to avoid flooding the
        queue with one entry per frame. Untracked guests (no ``track_id``) and
        non-guest surfaced outcomes (e.g. a resident-lookup fault) are surfaced
        here as before.
        """
        event.classification = decision.classification
        # A row written by the access controller is reported as a DB insert.
        if getattr(decision, "event_record", None) is not None:
            self._report_db_insert(decision.event_record)
        # Carry the Exit_Anomaly marker onto the event so the Guard_Dashboard can
        # label it distinctly and record a permit as an EXIT (Req 5.3, 5.4),
        # regardless of which surfacing path runs below.
        event.is_exit_anomaly = bool(getattr(decision, "is_exit_anomaly", False))
        event.is_guest_exit = bool(getattr(decision, "is_guest_exit", False))
        if not getattr(decision, "surfaced_to_guard", False):
            return

        # System faults (e.g. DB lookup failure) are reported as the current
        # error, not queued for manual review.
        if getattr(decision, "is_error", False):
            event.needs_manual_review = True
            event.manual_review_reason = decision.reason
            self._report_error(decision.reason or "Kesalahan tidak diketahui", event)
            return

        # A tracked guest's surfacing is deduplicated per track elsewhere.
        if (
            event.track_id is not None
            and decision.classification is Classification.GUEST
        ):
            return

        self._surface_to_guard(event, decision.reason)

    def _surface_to_guard(
        self, event: DetectionEvent, reason: Optional[str]
    ) -> None:
        """Flag an event for manual review and notify the queue/callback once."""
        event.needs_manual_review = True
        event.manual_review_reason = reason
        self.manual_review_queue.append(event)
        if self._on_manual_review is not None:
            self._on_manual_review(event)

    def _emit(self, event: DetectionEvent) -> None:
        """Notify the optional general event sink (live feed)."""
        if self._on_event is not None:
            self._on_event(event)

    # ------------------------------------------------------------------
    # Latency / timing helpers
    # ------------------------------------------------------------------
    def _finalize_latency(self, event: DetectionEvent, acquired_at: float) -> None:
        """Set ``processing_latency_ms`` = decision time - acquisition time.

        Computed from the monotonic clock so it is immune to wall-clock jumps,
        and only set once so a downstream access decision keeps the same value
        (Req 15.1).
        """
        if event.processing_latency_ms is not None:
            return
        elapsed_ms = int(round((self._monotonic() - acquired_at) * 1000.0))
        event.processing_latency_ms = max(0, elapsed_ms)

    def _wall_clock_from_monotonic(self, acquired_monotonic: float) -> datetime:
        """Best-effort wall-clock acquisition time for the event record.

        The pipeline measures latency on the monotonic clock but records a
        wall-clock ``acquired_at`` for auditability; the small offset between the
        two reads is immaterial at one-second timestamp precision (Req 10.3).
        """
        return self._wall_clock()

    # ------------------------------------------------------------------
    # Misc helpers
    # ------------------------------------------------------------------
    def _crop_region(
        self, frame: Any, box: BoundingBox, padding: float = 0.0
    ) -> Any:
        """Crop exactly one region for a bounding box (Req 3.1).

        Slices the frame to ``[y1:y2, x1:x2]`` for an ``(H, W, C)`` array. On any
        slicing error (an unusual frame type) the whole frame is returned so the
        OCR engine still receives exactly one region per box rather than raising.

        With ``padding`` > 0 the box grows by that fraction of its width/height
        on every side, clamped to the frame, so edge characters are kept.
        """
        try:
            x1, y1, x2, y2 = box.x1, box.y1, box.x2, box.y2
            if padding > 0:
                pad_x = int(round((x2 - x1) * padding))
                pad_y = int(round((y2 - y1) * padding))
                height, width = frame.shape[:2]
                x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
                x2, y2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
            return frame[y1:y2, x1:x2]
        except Exception:  # noqa: BLE001 - tolerate non-array frames in tests
            return frame

    def _below_ocr_line(self, frame: Any, box: BoundingBox) -> bool:
        """Return whether the box centre is at/below the OCR trigger line.

        Always ``True`` when the gate is disabled (ratio 0) or the frame height
        cannot be determined, so a gate problem never blocks OCR.
        """
        if self._ocr_min_y_ratio <= 0:
            return True
        try:
            height = frame.shape[0]
        except Exception:  # noqa: BLE001 - non-array frame: do not gate
            return True
        centre_y = (box.y1 + box.y2) / 2
        return centre_y >= self._ocr_min_y_ratio * height

    def _descriptor(self) -> str:
        """Return the source descriptor for logs, tolerating its absence."""
        try:
            return self._source.descriptor
        except Exception:  # noqa: BLE001 - a missing descriptor must not crash logs
            return "<sumber tidak diketahui>"


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _cfg(config: Any, key: str, default: Any) -> Any:
    """Read a dotted config key, falling back to ``default`` when absent/None."""
    try:
        value = config.get(key)
    except (KeyError, AttributeError):
        return default
    return default if value is None else value
