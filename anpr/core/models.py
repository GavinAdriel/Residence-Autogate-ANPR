"""Shared value objects and enumerations for the ANPR Autogate System.

These dataclasses and enums are the vocabulary shared across every component.
They are pure data containers with no behavior and no I/O, so they can be
imported freely by both the pure-core logic and the I/O adapters without
creating coupling to any concrete implementation (Requirement 14.4).

See .kiro/specs/anpr-autogate-system/design.md (Data Models and Components
sections) for the authoritative field definitions.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Optional

# ---------------------------------------------------------------------------
# Primitive type aliases
# ---------------------------------------------------------------------------

# Sentinel used in the Event_Log for numeric metrics that are unavailable.
# Per the design data model, absent metric values are stored explicitly as the
# string "N/A" rather than being omitted (Req 10.4, 15.5, 16.4).
NA_SENTINEL = "N/A"


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class Classification(str, Enum):
    """Resident/guest classification produced by the Access_Controller."""

    RESIDENT = "RESIDENT"
    GUEST = "GUEST"


class DirectionOutcome(str, Enum):
    """Direction outcome, derived from which camera saw the vehicle.

    INBOUND / OUTBOUND come from the camera configured as ``cameras.inbound`` /
    ``cameras.outbound``. UNDETERMINED means the camera id is missing or
    unmapped, and the event is surfaced to the guard.
    """

    INBOUND = "INBOUND"
    OUTBOUND = "OUTBOUND"
    UNDETERMINED = "UNDETERMINED"


class GrantMethod(str, Enum):
    """How (or whether) a gate-open was granted for an access attempt."""

    AUTOMATIC = "AUTOMATIC"
    MANUAL = "MANUAL"
    NONE = "NONE"


class EventKind(str, Enum):
    """The kind of Event_Log record."""

    ENTRY = "ENTRY"
    EXIT = "EXIT"
    MANUAL = "MANUAL"
    ANOMALY = "ANOMALY"
    REVIEW = "REVIEW"


class EntryState(str, Enum):
    """Open/closed tracking state for Open_Entry_Record correlation.

    NA represents the design's "N/A" state for records that are not entry
    records and therefore have no open/closed lifecycle.
    """

    OPEN = "OPEN"
    CLOSED = "CLOSED"
    NA = "N/A"


class EnvironmentLabel(str, Enum):
    """Deployment environment label persisted with every event (Req 15.2)."""

    LOCAL_TEST = "local-test"
    FIELD = "field"


# ---------------------------------------------------------------------------
# Geometry / detection value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned bounding box in pixel coordinates (x1, y1, x2, y2)."""

    x1: int
    y1: int
    x2: int
    y2: int


@dataclass(frozen=True)
class Detection:
    """A single detected vehicle produced by the YOLO26_Detector wrapper."""

    box: BoundingBox
    confidence: float  # inclusive 0.0..1.0
    track_id: Optional[int] = None  # persistent tracker id, when available


# ---------------------------------------------------------------------------
# OCR / normalization value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OcrResult:
    """Result of reading a cropped plate region with the OCR_Engine."""

    text: Optional[str]  # None => no readable text
    confidence: float  # inclusive 0.0..1.0
    timed_out: bool = False


@dataclass(frozen=True)
class NormalizationResult:
    """Result of normalizing raw OCR text with the Plate_Normalizer."""

    normalized: str  # uppercase, alnum-only (may be empty)
    is_valid: bool  # conforms to Indonesian_Plate_Format
    raw: str  # original text retained
    reason: Optional[str] = None  # non-empty rejection reason when invalid


# ---------------------------------------------------------------------------
# Pipeline event object
# ---------------------------------------------------------------------------


@dataclass
class DetectionEvent:
    """Accumulator value object flowing through the pipeline.

    A single DetectionEvent is created when a detection is retained and is
    enriched as it passes through OCR -> normalization -> direction -> access
    control, until it is written as exactly one Event_Log record when it
    results in an access attempt. All fields are optional so the event can be
    built incrementally.
    """

    # Identity / timing
    event_id: Optional[str] = None
    timestamp: Optional[datetime] = None
    acquired_at: Optional[datetime] = None  # frame acquisition time (t0)

    # Detection
    box: Optional[BoundingBox] = None
    detection_confidence: Optional[float] = None
    track_id: Optional[int] = None
    # Identity of the camera that produced this detection. Stamped by the
    # pipeline so direction can be resolved from the camera and so the correct
    # ``ANPR_Log.Camera_ID`` (NOT NULL FK) is written per event.
    camera_id: Optional[int] = None

    # OCR / normalization
    ocr_text: Optional[str] = None
    ocr_confidence: Optional[float] = None
    ocr_timed_out: bool = False
    normalized_plate: Optional[str] = None
    is_format_valid: Optional[bool] = None
    normalization_reason: Optional[str] = None

    # Direction / classification
    direction: Optional[DirectionOutcome] = None
    classification: Optional[Classification] = None

    # Guard-provided correction (manual entry / confirmation)
    guard_plate: Optional[str] = None

    # Image reference
    image_ref: Optional["ImageRef"] = None

    # Metrics
    processing_latency_ms: Optional[int] = None

    # Flags for the manual-review queue
    needs_manual_review: bool = False
    manual_review_reason: Optional[str] = None
    # True when surfaced as an OUTBOUND exit with no matching open entry
    # (dual-camera-exit-correlation Req 5.3). Lets the Guard_Dashboard label the
    # entry distinctly ("leaving without a ticket") and record a guard permit as
    # an EXIT row rather than a plain manual grant.
    is_exit_anomaly: bool = False
    # True when surfaced as an OUTBOUND guest exit whose open entry ticket was
    # found. The guard must still press "Buka Gerbang"; the permit is recorded as
    # an EXIT row and closes the matched entry.
    is_guest_exit: bool = False


# ---------------------------------------------------------------------------
# Access-control / gate value objects
# ---------------------------------------------------------------------------


@dataclass
class AccessDecision:
    """Outcome of an Access_Controller decision for an access attempt.

    ``detected_plate`` carries the normalized plate the controller classified so
    a guest surfaced to the guard can have its plate pre-filled on the manual
    entry-permit control without the guard retyping it. ``event_record`` is set
    only when a record was actually appended; for a guest (not auto-logged, Req
    4.5) it stays ``None`` because the single guest row is written later, by the
    guard's Open Gate action.
    """

    classification: Optional[Classification] = None
    grant_method: GrantMethod = GrantMethod.NONE
    gate_requested: bool = False
    surfaced_to_guard: bool = False
    reason: Optional[str] = None
    detected_plate: Optional[str] = None
    event_record: Optional["EventRecord"] = None
    # True when an OUTBOUND guest detection had no matching Open_Entry_Record
    # (dual-camera-exit-correlation Req 5.3). Lets the Guard_Dashboard present a
    # "leaving without a ticket" anomaly distinctly from a normal guest entry.
    is_exit_anomaly: bool = False
    # True when an OUTBOUND guest detection matched an open entry ticket. The
    # exit is NOT auto-granted: it is surfaced and needs the guard's button.
    is_guest_exit: bool = False
    # True when the decision was caused by a system fault (e.g. a DB lookup
    # failure). Such faults are reported as a current-error message instead of
    # being queued for manual review.
    is_error: bool = False


@dataclass(frozen=True)
class GateResult:
    """Completion result of a gate-open action."""

    success: bool
    detail: str = ""


# ---------------------------------------------------------------------------
# Persistence records
# ---------------------------------------------------------------------------


@dataclass
class EventRecord:
    """Full Event_Log schema (design Data Models section).

    Absent values are represented explicitly (empty string, None, or the
    ``NA_SENTINEL`` for numeric metrics) rather than being omitted
    (Req 10.4, 10.8, 15.5, 16.4).
    """

    id: str
    timestamp: str  # ISO-8601 with date, time, and tz offset (Req 10.3)
    ocr_plate: str = ""
    guard_plate: str = ""  # empty when no guard correction (Req 10.4)
    normalized_plate: str = ""  # shared entry/exit correlation key (Req 8.1)
    classification: Optional[Classification] = None
    direction: Optional[DirectionOutcome] = None
    grant_method: GrantMethod = GrantMethod.NONE
    event_kind: Optional[EventKind] = None
    entry_state: EntryState = EntryState.NA
    closed_by_event_id: Optional[str] = None
    image_ref: Optional[str] = None  # empty/None when capture disabled/failed
    # Metrics: a valid float in 0.0..1.0 / ms, or NA_SENTINEL when unavailable.
    # The sentinel is the *domain* representation of an absent metric; the
    # event-log repository converts it to SQL NULL at the persistence boundary
    # because the ANPR_Log metric columns are DECIMAL and cannot hold "N/A".
    detection_confidence: "float | str" = NA_SENTINEL
    ocr_confidence: "float | str" = NA_SENTINEL
    processing_latency_ms: "int | str" = NA_SENTINEL
    environment_label: Optional[EnvironmentLabel] = None
    # --- anpr_system schema fields ---------------------------------------
    # Camera_ID is NOT NULL in ANPR_Log and references the Camera table, so a
    # record must always carry the id of the camera that produced it.
    camera_id: Optional[int] = None
    # Vehicle_ID is a nullable FK: set for a matched resident vehicle, NULL for
    # a guest or an unmatched plate.
    vehicle_id: Optional[int] = None
    # Log_ID assigned by MySQL on insert (AUTO_INCREMENT). Populated by the
    # repository after ``append`` so callers can attach child rows such as the
    # Images reference, whose Log_ID FK is NOT NULL.
    log_id: Optional[int] = None


@dataclass
class ResidentRecord:
    """A registered resident plate record in the Resident_Database.

    In the ``anpr_system`` schema the plate lives on the ``Vehicle`` table and
    the owner on ``Resident``; a lookup therefore joins the two. ``id`` is the
    ``Resident_ID`` and ``vehicle_id`` the matched ``Vehicle_ID``, which the
    access controller writes to ``ANPR_Log.Vehicle_ID``. ``resident_name`` is
    carried so the monitoring views can show the owner without a second query.
    """

    id: str
    normalized_plate: str  # uppercase, alnum, Indonesian_Plate_Format
    created_at: str  # ISO-8601 with tz
    updated_at: str  # ISO-8601 with tz
    vehicle_id: Optional[int] = None  # ANPR_Log.Vehicle_ID FK target
    resident_name: str = ""  # Resident.Resident_Name
    license_plate: str = ""  # Vehicle.License_Plate_Number (as registered)


@dataclass(frozen=True)
class ImageRef:
    """Reference to a stored snapshot + thumbnail for an event."""

    event_id: str
    snapshot_path: str  # compressed snapshot, smaller than original (Req 11.4)
    thumbnail_path: str  # longest edge <= configured max (Req 11.4)
    captured_at: str  # ISO-8601


# ---------------------------------------------------------------------------
# Configuration error value object
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfigError:
    """A single configuration validation failure.

    Names the offending setting so the composition root can refuse to start
    the affected component (Req 14.5).
    """

    key: str
    message: str
