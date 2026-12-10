"""Composition root for the ANPR Autogate System.

This is the single place where configuration is read and concrete component
implementations are selected and wired together (Requirement 14.2, 14.4). No
core component imports a concrete peer implementation: every concrete choice --
which :class:`VideoSource`, which :class:`GateController`, the MySQL
repositories, and the image store -- is made here from configuration values
alone. Direction comes from which camera saw the vehicle (``cameras.inbound`` /
``cameras.outbound``). Only the Guard dashboard is wired (Req 6.2, 6.3).

Startup ordering (see design.md "Startup ordering" and Requirements 9.6, 14.5):

1. Load configuration through the :class:`~anpr.config.provider.ConfigProvider`
   and run :meth:`ConfigProvider.validate`. Every reported
   :class:`~anpr.core.models.ConfigError` is logged naming the offending
   setting, and startup is refused so an affected component never starts with a
   missing/invalid required value (Req 14.5).
2. Connect to MySQL from ``database.{host,port,name,user,password}`` (eager,
   10-second connect timeout) and verify the required tables are present; a
   connect failure or a missing table halts startup (Req 1.4, 1.5, 9.7).
3. Build the persistence repositories (MySQL-backed resident + event-log) and
   the image store from ``storage.*`` over the shared connection.
4. Select each video source from ``cameras.<side>.type`` (Req 1.2, 1.3).
5. Select the gate from ``gate.mode`` (Req 6.4).
6. Load the detector weights *before* the first frame / before the pipeline
   starts; on a weights-load failure log the offending path and halt pipeline
   startup (Req 2.1, 2.5).
7. Construct the :class:`~anpr.pipeline.pipeline.DetectionPipeline`, wiring the
   detector, OCR engine, normalizer, access controller, repositories, gate, and
   image store.
8. Launch the Guard dashboard and start the ingest loop.

Offline by default (Req 14.3): the composition root performs no outbound cloud
or internet connection; the only network egress is the local MySQL connection
and the optional IP-camera stream selected via ``cameras.<side>.type = ip``.

The non-GUI builders and :func:`build_application` are deliberately free of any
PyQt5 dependency so the wiring can be exercised headlessly; the Guard dashboard
is constructed only inside :func:`main`, behind the same guarded PyQt5 import
used elsewhere in the codebase.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from anpr.config.provider import ConfigProvider
from anpr.core.access_controller import AccessController
from anpr.core.interfaces import (
    EventLogRepository,
    GateController,
    ImageStore,
    OcrEngine,
    ResidentRepository,
    VideoSource,
)
from anpr.core.models import ConfigError, EnvironmentLabel
from anpr.core.normalizer import PlateNormalizer
from anpr.detection.detector import (
    DEFAULT_DETECTION_THRESHOLD,
    DEFAULT_WEIGHTS_PATH,
    WeightsLoadError,
    YoloVehicleDetector,
)
from anpr.gate.controller import (
    DEFAULT_RESPONSE_TIMEOUT_S,
    HardwareGate,
    HardwareInterface,
    SimulatedGate,
)
from anpr.imaging.store import DiskImageStore, create_image_store
from anpr.ocr.engine import FastPlateOcrEngine
from anpr.persistence.db import Database, MissingTableError
from anpr.persistence.event_log_repo import MySqlEventLogRepository
from anpr.persistence.resident_repo import MySqlResidentRepository
from anpr.direction.resolver import create_direction_resolver
from anpr.pipeline.pipeline import (
    DetectionPipeline,
    RecentEntryRegistry,
)
from anpr.pipeline.track_aggregator import TrackAggregator
from anpr.pipeline.video_source import (
    IpCameraVideoSource,
    WebcamVideoSource,
)

logger = logging.getLogger(__name__)

# Config selector values (mirrors the schema in default_config.yaml).
CAMERA_WEBCAM = "webcam"
CAMERA_IP = "ip"
GATE_SIMULATION = "simulation"
GATE_HARDWARE = "hardware"


class StartupError(RuntimeError):
    """Raised when the system cannot start with the resolved configuration.

    Carries the human-readable reason (e.g. the list of configuration errors or
    an unsupported selector value) so the entrypoint can log it and exit without
    starting a partially-wired system (Req 14.5).
    """


def _cfg(config: Any, key: str, default: Any) -> Any:
    """Read a dotted config key, falling back to ``default`` when absent/None."""
    try:
        value = config.get(key)
    except (KeyError, AttributeError):
        return default
    return default if value is None else value


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def create_config_provider(
    config_path: Optional[str] = None,
    env: Optional[Any] = None,
) -> ConfigProvider:
    """Construct the :class:`ConfigProvider` (file + environment overrides)."""
    return ConfigProvider(config_path=config_path, env=env)


def validate_config_or_halt(config: ConfigProvider) -> None:
    """Validate configuration and refuse to start on any error (Req 14.5).

    Every :class:`ConfigError` is logged naming the offending setting; if any
    error is present a :class:`StartupError` is raised so no affected component
    starts with a missing or invalid required value.
    """
    errors: list[ConfigError] = config.validate()
    if not errors:
        return
    for error in errors:
        logger.error(
            "Configuration error for '%s': %s", error.key, error.message
        )
    summary = "; ".join(f"{e.key}: {e.message}" for e in errors)
    raise StartupError(
        f"Refusing to start: {len(errors)} configuration error(s): {summary}"
    )


def resolve_environment_label(config: ConfigProvider) -> Optional[EnvironmentLabel]:
    """Resolve ``environment.label`` into an :class:`EnvironmentLabel` (Req 15.2)."""
    label = _cfg(config, "environment.label", None)
    if label is None:
        return None
    try:
        return EnvironmentLabel(label)
    except ValueError:
        logger.warning("Unknown environment.label %r; leaving unset.", label)
        return None


CAMERA_SIDES = ("inbound", "outbound")


def configured_camera_sides(config: ConfigProvider) -> list[str]:
    """Return the configured ``cameras.*`` sides, inbound first.

    The key name is the direction, so the sides present decide the mode: one
    side is a single-camera gate with a fixed direction, both sides is a
    two-camera lane. Raises :class:`StartupError` when none is configured.
    """
    sides = [side for side in CAMERA_SIDES if _cfg(config, f"cameras.{side}", None)]
    if not sides:
        raise StartupError(
            "No camera configured: set cameras.inbound and/or cameras.outbound."
        )
    return sides


def resolve_camera_id(config: ConfigProvider) -> Optional[int]:
    """Resolve the primary camera's id into the ``ANPR_Log.Camera_ID`` to log.

    The primary camera is the first configured side (inbound, else outbound). The
    controller uses it only as a fallback; every detection carries its own
    camera id.

    ``ANPR_Log.Camera_ID`` is NOT NULL with a foreign key to ``Camera``, so this
    id must match a seeded ``Camera`` row or MySQL rejects every event insert.
    A non-integer value is logged and left unset rather than silently coerced,
    which surfaces the misconfiguration as a failing write instead of writing
    events against the wrong camera.
    """
    sides = [s for s in CAMERA_SIDES if _cfg(config, f"cameras.{s}", None)]
    if not sides:
        logger.warning(
            "No cameras configured; ANPR_Log.Camera_ID is NOT NULL, so event "
            "writes will fail until a camera is configured."
        )
        return None
    return _resolve_side_camera_id(config, sides[0])


# ---------------------------------------------------------------------------
# Concrete-implementation selection (purely from config values, Req 14.2, 14.4)
# ---------------------------------------------------------------------------
def _build_source_from(config: ConfigProvider, prefix: str) -> VideoSource:
    """Build a video source from a camera config sub-tree rooted at ``prefix``.

    Reads ``{prefix}.type`` and the matching address key. ``prefix`` is
    ``cameras.inbound`` or ``cameras.outbound`` (Req 1.1, 1.2, 1.3, 14.4):
    ``webcam`` -> :class:`WebcamVideoSource` addressed by ``device_index``;
    ``ip`` -> :class:`IpCameraVideoSource` addressed by ``stream_url``.
    """
    camera_type = _cfg(config, f"{prefix}.type", CAMERA_WEBCAM)
    if camera_type == CAMERA_WEBCAM:
        device_index = int(_cfg(config, f"{prefix}.device_index", 0))
        logger.info(
            "Selecting WebcamVideoSource for %s (device_index=%d).",
            prefix,
            device_index,
        )
        return WebcamVideoSource(device_index)
    if camera_type == CAMERA_IP:
        stream_url = str(_cfg(config, f"{prefix}.stream_url", ""))
        logger.info(
            "Selecting IpCameraVideoSource for %s (stream_url=%r).", prefix, stream_url
        )
        return IpCameraVideoSource(stream_url)
    raise StartupError(
        f"Unsupported {prefix}.type {camera_type!r}; expected "
        f"{CAMERA_WEBCAM!r} or {CAMERA_IP!r}."
    )


def build_gate(
    config: ConfigProvider,
    *,
    hardware_interface: Optional[HardwareInterface] = None,
) -> GateController:
    """Select the gate controller from ``gate.mode`` (Req 6.4, 14.4).

    ``simulation`` -> :class:`SimulatedGate`; ``hardware`` -> :class:`HardwareGate`
    driven by an injected :class:`HardwareInterface` (the field relay/PLC driver).
    The hardware interface is not shipped in this phase, so ``hardware`` mode
    requires the caller to supply the driver; otherwise gate startup is halted
    with a clear error (Req 14.5).
    """
    mode = _cfg(config, "gate.mode", GATE_SIMULATION)
    if mode == GATE_SIMULATION:
        logger.info("Selecting SimulatedGate (gate.mode=simulation).")
        return SimulatedGate()
    if mode == GATE_HARDWARE:
        if hardware_interface is None:
            raise StartupError(
                "gate.mode 'hardware' requires a hardware interface driver "
                "(relay/PLC), which is not provided in this phase; supply one "
                "via build_application(hardware_interface=...) or use "
                "gate.mode 'simulation'."
            )
        timeout = _cfg(
            config, "gate.hardware_response_timeout_s", DEFAULT_RESPONSE_TIMEOUT_S
        )
        logger.info(
            "Selecting HardwareGate (gate.mode=hardware, response_timeout_s=%s).",
            timeout,
        )
        return HardwareGate(hardware_interface, response_timeout_s=timeout)
    raise StartupError(
        f"Unsupported gate.mode {mode!r}; expected "
        f"{GATE_SIMULATION!r} or {GATE_HARDWARE!r}."
    )


def build_repositories(
    config: ConfigProvider,
) -> tuple[Database, ResidentRepository, EventLogRepository]:
    """Build the shared MySQL database and its repositories (Req 9.1).

    A single :class:`Database` connection (from ``database.{host,port,name,user,
    password}``) is shared by both repositories so they use the same connection,
    access lock, and liveness check. The connection is opened eagerly with a
    10-second connect timeout (Req 1.1); once connected, the required tables are
    verified before startup proceeds (Req 1.5, 9.6).

    A connect failure raises :class:`ConnectionError` and a missing table raises
    :class:`MissingTableError`; both are mapped here to :class:`StartupError`
    (logging the configured host/port and the missing table name respectively)
    so no partially-wired system starts (Req 1.4, 1.5, 9.7). The only egress is
    the local MySQL connection over the configured address (Req 14.3).
    """
    host = str(_cfg(config, "database.host", "127.0.0.1"))
    port = int(_cfg(config, "database.port", 3306))
    name = str(_cfg(config, "database.name", "anpr_system"))
    user = str(_cfg(config, "database.user", "anpr"))
    password = str(_cfg(config, "database.password", ""))
    # Optional TLS CA bundle. Empty by default (local Docker, no TLS); set to a
    # PEM path (e.g. the AWS RDS global-bundle.pem) to encrypt a remote link.
    ssl_ca = str(_cfg(config, "database.ssl_ca", "")) or None

    secured = " (TLS)" if ssl_ca else ""
    logger.info(
        "Connecting to MySQL at %s:%d (database %r)%s.", host, port, name, secured
    )
    try:
        database = Database(
            host=host,
            port=port,
            name=name,
            user=user,
            password=password,
            ssl_ca=ssl_ca,
        )
    except ConnectionError as exc:
        logger.error("Cannot connect to MySQL at %s:%d: %s", host, port, exc)
        raise StartupError(
            f"Cannot connect to MySQL at {host}:{port}: {exc}"
        ) from exc

    # Verify the externally-owned schema is present before wiring anything
    # onto it (Req 1.5, 9.6).
    try:
        database.check_required_tables()
    except MissingTableError as exc:
        logger.error("Required MySQL table missing: %s", exc)
        raise StartupError(str(exc)) from exc

    resident_repo = MySqlResidentRepository(database)
    event_log_repo = MySqlEventLogRepository(database)
    return database, resident_repo, event_log_repo


def build_image_store(config: ConfigProvider, database: Database) -> DiskImageStore:
    """Build the on-disk image store from ``storage.*`` (Req 11)."""
    return create_image_store(config, database)


def build_detector(config: ConfigProvider) -> YoloVehicleDetector:
    """Build the vehicle detector from ``model.*`` (weights not yet loaded)."""
    return YoloVehicleDetector(
        weights_path=str(_cfg(config, "model.weights_path", DEFAULT_WEIGHTS_PATH)),
        detection_threshold=_cfg(
            config, "model.detection_threshold", DEFAULT_DETECTION_THRESHOLD
        ),
    )


def build_ocr_engine(config: ConfigProvider) -> OcrEngine:
    """Build and load the fast-plate-ocr engine from ``ocr.*`` (Req 3, 14.4).

    The model is loaded here from the local ``ocr.model_path`` /
    ``ocr.plate_config_path`` files so a missing or broken model halts startup
    instead of failing on the first vehicle (fail safe at startup).
    """
    model_path = str(_cfg(config, "ocr.model_path", ""))
    plate_config_path = str(_cfg(config, "ocr.plate_config_path", ""))
    logger.info("Building FastPlateOcrEngine (model=%r).", model_path)
    engine = FastPlateOcrEngine(model_path, plate_config_path)
    try:
        engine.load()
    except Exception as exc:  # noqa: BLE001 - any load failure halts startup
        logger.error("Failed to load fast-plate-ocr model: %s", exc)
        raise StartupError(f"Failed to load fast-plate-ocr model: {exc}") from exc
    return engine


def _build_loaded_detector(config: ConfigProvider) -> YoloVehicleDetector:
    """Build and load an extra detector instance (one per additional camera)."""
    extra = build_detector(config)
    load_detector_weights_or_halt(extra)
    return extra


def load_detector_weights_or_halt(detector: YoloVehicleDetector) -> None:
    """Load detector weights before the first frame, halting on failure.

    Requirement 2.1: weights are loaded at startup, before any frame is
    processed. Requirement 2.5: on a weights-load failure the offending path is
    logged and pipeline startup is halted (surfaced here as a
    :class:`StartupError`).
    """
    try:
        detector.load()
    except WeightsLoadError as exc:
        logger.error(
            "Halting pipeline startup: could not load detector weights from "
            "'%s': %s",
            exc.weights_path,
            exc,
        )
        raise StartupError(
            f"Detector weights could not be loaded from '{exc.weights_path}'."
        ) from exc


def build_access_controller(
    resident_repo: ResidentRepository,
    event_log_repo: EventLogRepository,
    gate: GateController,
    environment_label: Optional[EnvironmentLabel],
    camera_id: Optional[int] = None,
    image_store: Optional[DiskImageStore] = None,
) -> AccessController:
    """Wire the pure access-control orchestrator over its collaborators.

    ``camera_id`` (the primary ``cameras.*.id``) is the fallback stamped onto a
    logged event that carries no camera id of its own:
    ``ANPR_Log.Camera_ID`` is NOT NULL with a foreign key to ``Camera``.
    ``image_store`` lets the controller attach a captured image to the logged
    event once MySQL has assigned its ``Log_ID``.
    """
    return AccessController(
        resident_repo,
        event_log_repo,
        gate,
        environment_label=environment_label,
        camera_id=camera_id,
        image_store=image_store,
    )


# ---------------------------------------------------------------------------
# Camera pipelines (one per configured ``cameras.*`` entry)
# ---------------------------------------------------------------------------
@dataclass
class CameraPipeline:
    """One camera's fully-wired pipeline plus the state the GUI needs to wire it.

    Bundles the per-camera id, its own :class:`TrackAggregator` (so two cameras'
    tracker id spaces never collide, Req 6.1), a human-readable label, and
    whether this is the primary feed to render in the single live-view pane.
    """

    camera_id: Optional[int]
    label: str
    pipeline: DetectionPipeline
    track_aggregator: TrackAggregator
    is_primary: bool = False
    # Shared recent-entry memory (dual-camera only). The guard dashboard records a
    # permitted guest entry here so the outbound camera's same-pass glimpse is
    # reconciled for guests exactly as it is for residents.
    recent_entries: Optional[RecentEntryRegistry] = None


def build_camera_pipelines(
    config: ConfigProvider,
    detector: YoloVehicleDetector,
    ocr_engine: OcrEngine,
    normalizer: PlateNormalizer,
    access_controller: AccessController,
    *,
    on_event: Optional[Callable[[Any], None]] = None,
    on_manual_review: Optional[Callable[[Any], None]] = None,
    on_error: Optional[Callable[[str], None]] = None,
    on_db_insert: Optional[Callable[[Any], None]] = None,
    detector_factory: Optional[Callable[[], Any]] = None,
) -> list[CameraPipeline]:
    """Build one pipeline per configured ``cameras.*`` entry.

    The key name is the direction: ``cameras.inbound`` is INBOUND and
    ``cameras.outbound`` is OUTBOUND. One entry gives a single-camera gate with a
    fixed direction; both entries give a two-camera lane. All pipelines share the
    detector, OCR, normalizer, access controller, a camera-id direction resolver
    and a :class:`RecentEntryRegistry` (same-pass reconciliation). Each pipeline
    has its OWN :class:`TrackAggregator` so identical tracker ids never collide
    (Req 6.1). The first configured side (inbound, else outbound) is primary.

    ``detector_factory`` (optional) builds an additional, already-loaded detector.
    The primary pipeline uses ``detector`` and each further pipeline gets its own
    instance from the factory, so every camera has its own model and tracker
    state. A shared ``track(persist=True)`` model would interleave both cameras'
    frames in one tracker (mixing track ids) and race on its lazy first-call
    setup across the pipeline threads.
    """
    sides = configured_camera_sides(config)

    # Shared resolver + reconciliation registry, built once. Each pipeline reads
    # ``pipeline.reconciliation_window_s`` itself via ``from_config``.
    resolver = create_direction_resolver(config)
    registry = RecentEntryRegistry()
    staleness = int(_cfg(config, "pipeline.track_staleness_frames", 1))

    pipelines: list[CameraPipeline] = []
    for index, side in enumerate(sides):
        is_primary = index == 0
        prefix = f"cameras.{side}"
        camera_id = _resolve_side_camera_id(config, side)
        source = _build_source_from(config, prefix)
        aggregator = TrackAggregator(staleness_frames=staleness)
        side_detector = (
            detector if (is_primary or detector_factory is None) else detector_factory()
        )
        pipeline = DetectionPipeline.from_config(
            config,
            source,
            side_detector,
            ocr_engine,
            normalizer,
            access_controller,
            track_aggregator=aggregator,
            camera_id=camera_id,
            direction_resolver=resolver,
            recent_entry_registry=registry,
            on_event=on_event,
            on_manual_review=on_manual_review,
            on_error=on_error,
            on_db_insert=on_db_insert,
        )
        logger.info(
            "Built %s camera pipeline (camera_id=%s).", side, camera_id
        )
        pipelines.append(
            CameraPipeline(
                camera_id=camera_id,
                label=side,
                pipeline=pipeline,
                track_aggregator=aggregator,
                is_primary=is_primary,
                recent_entries=registry,
            )
        )
    return pipelines


def _resolve_side_camera_id(config: ConfigProvider, side: str) -> Optional[int]:
    """Resolve ``cameras.{side}.id`` to an int Camera_ID (or None)."""
    raw = _cfg(config, f"cameras.{side}.id", None)
    if raw is None:
        logger.warning("cameras.%s.id is not configured.", side)
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        logger.error("Invalid cameras.%s.id %r; expected integer.", side, raw)
        return None


# ---------------------------------------------------------------------------
# Application assembly (non-GUI; headless-testable)
# ---------------------------------------------------------------------------
@dataclass
class Application:
    """The fully-wired, non-GUI object graph produced by the composition root.

    Holds every selected concrete implementation plus the assembled pipeline so
    the entrypoint (or a headless test) can launch the dashboards and start the
    ingest loop. GUI widgets are intentionally *not* part of this graph.
    """

    config: ConfigProvider
    environment_label: Optional[EnvironmentLabel]
    database: Database
    resident_repo: ResidentRepository
    event_log_repo: EventLogRepository
    image_store: DiskImageStore
    video_source: VideoSource
    gate: GateController
    normalizer: PlateNormalizer
    detector: YoloVehicleDetector
    ocr_engine: OcrEngine
    access_controller: AccessController
    track_aggregator: TrackAggregator
    pipeline: DetectionPipeline
    # All camera pipelines (one per configured ``cameras.*`` entry).
    # ``pipeline``/``track_aggregator``/``video_source`` above mirror the primary
    # pipeline so existing single-camera callers and tests are unaffected.
    camera_pipelines: list["CameraPipeline"] = field(default_factory=list)


def build_application(
    config_path: Optional[str] = None,
    *,
    env: Optional[Any] = None,
    load_weights: bool = True,
    hardware_interface: Optional[HardwareInterface] = None,
    on_event: Optional[Callable[[Any], None]] = None,
    on_manual_review: Optional[Callable[[Any], None]] = None,
) -> Application:
    """Read configuration and wire the whole non-GUI object graph in order.

    Runs the startup ordering documented in the module docstring: validate
    configuration (Req 14.5), connect to MySQL and verify tables, build
    persistence/imaging, select the video source/gate purely from config
    (Req 14.2, 14.4), load the detector weights before the pipeline is
    constructed (Req 2.1), then assemble the pipeline. Raises
    :class:`StartupError` when configuration is invalid, MySQL cannot be reached
    or a required table is missing, a selector value is unsupported, or the
    detector weights cannot be loaded.

    ``load_weights`` may be set ``False`` for headless wiring tests that inject a
    detector model factory of their own.
    """
    config = create_config_provider(config_path, env=env)

    # Step 1: refuse to start on any configuration error (Req 14.5).
    validate_config_or_halt(config)
    environment_label = resolve_environment_label(config)

    # Step 2-3: connect to MySQL + verify tables, then persistence + imaging
    # over the shared connection (local MySQL/disk only, Req 14.3).
    database, resident_repo, event_log_repo = build_repositories(config)
    image_store = build_image_store(config, database)

    # Step 4-5: concrete selection purely from config (Req 14.2, 14.4).
    gate = build_gate(config, hardware_interface=hardware_interface)

    # Pure collaborators. The controller's single
    # ``camera_id`` is a fallback only; each detection carries its own camera id
    # (stamped by its pipeline), which the controller prefers when writing.
    normalizer = PlateNormalizer()
    ocr_engine = build_ocr_engine(config)
    access_controller = build_access_controller(
        resident_repo,
        event_log_repo,
        gate,
        environment_label,
        camera_id=resolve_camera_id(config),
        image_store=image_store,
    )

    # Step 6: load detector weights BEFORE constructing/starting any pipeline
    # so the first frame is never processed against unloaded weights (Req 2.1).
    detector = build_detector(config)
    if load_weights:
        load_detector_weights_or_halt(detector)

    # Step 7: assemble the camera pipeline(s) over the abstractions, selected
    # purely from the configured ``cameras.*`` entries (one or two).
    camera_pipelines = build_camera_pipelines(
        config,
        detector,
        ocr_engine,
        normalizer,
        access_controller,
        on_event=on_event,
        on_manual_review=on_manual_review,
    )
    primary = next(
        (cp for cp in camera_pipelines if cp.is_primary), camera_pipelines[0]
    )

    return Application(
        config=config,
        environment_label=environment_label,
        database=database,
        resident_repo=resident_repo,
        event_log_repo=event_log_repo,
        image_store=image_store,
        video_source=primary.pipeline.source,  # mirrors the primary camera
        gate=gate,
        normalizer=normalizer,
        detector=detector,
        ocr_engine=ocr_engine,
        access_controller=access_controller,
        track_aggregator=primary.track_aggregator,
        pipeline=primary.pipeline,
        camera_pipelines=camera_pipelines,
    )


# ---------------------------------------------------------------------------
# Entrypoint (GUI): launches the Guard dashboard + ingest loop
# ---------------------------------------------------------------------------
def _configure_logging() -> None:
    """Configure basic console logging when the app owns the root logger."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )


def main(
    config_path: Optional[str] = None,
    *,
    hardware_interface: Optional[HardwareInterface] = None,
) -> int:
    """Compose the system, launch the Guard dashboard, and run the ingest loop.

    Wires the non-GUI object graph in the documented startup order, constructs
    the Guard dashboard behind a guarded PyQt5 import, marshals the pipeline's
    live-feed and manual-review callbacks onto the GUI thread via a Qt signal
    bridge, starts the :class:`DetectionPipeline` on a background thread, and
    runs the Qt event loop. Returns the Qt exit code.

    Raises :class:`StartupError` when configuration is invalid, a selector value
    is unsupported, the detector weights cannot be loaded, or PyQt5 is not
    installed.
    """
    import threading

    _configure_logging()

    # On Windows, importing PyQt5 before torch makes torch's native DLLs
    # (c10.dll and its dependencies) fail to initialize with WinError 1114,
    # because Qt loads conflicting runtime DLLs first. Pre-import torch here so
    # its DLLs load before Qt's; the detector (via ultralytics) needs torch
    # anyway. Guarded so the entrypoint still runs if torch is absent.
    try:
        import torch  # noqa: F401  (pre-imported for Windows DLL load ordering)
    except ImportError:
        pass
    # onnxruntime (fast-plate-ocr) has the same Windows DLL clash with Qt
    # ("DLL initialization routine failed"), so it is pre-imported too.
    try:
        import onnxruntime  # noqa: F401  (pre-imported for Windows DLL load ordering)
    except ImportError:
        pass

    # --- Guarded PyQt5 import (matches the codebase's pre-install pattern) ---
    try:
        from PyQt5.QtCore import QObject, pyqtSignal
        from PyQt5.QtWidgets import QApplication
    except ModuleNotFoundError as exc:  # pragma: no cover - only pre-install
        raise StartupError(
            "PyQt5 is required to launch the Guard dashboard but is "
            f"not installed: {exc}"
        ) from exc

    from anpr.ui.guard_dashboard import GuardDashboard

    # --- Configuration + non-GUI components (Req 14.2, 14.4, 14.5) ----------
    config = create_config_provider(config_path)
    validate_config_or_halt(config)
    environment_label = resolve_environment_label(config)

    database, resident_repo, event_log_repo = build_repositories(config)
    image_store = build_image_store(config, database)
    gate = build_gate(config, hardware_interface=hardware_interface)
    normalizer = PlateNormalizer()
    ocr_engine = build_ocr_engine(config)
    camera_id = resolve_camera_id(config)
    access_controller = build_access_controller(
        resident_repo,
        event_log_repo,
        gate,
        environment_label,
        camera_id=camera_id,
        image_store=image_store,
    )

    # Load detector weights BEFORE any pipeline starts (Req 2.1, 2.5).
    detector = build_detector(config)
    load_detector_weights_or_halt(detector)

    # --- GUI: dashboards + cross-thread callback bridge ---------------------
    app = QApplication.instance() or QApplication([])

    class _EventBridge(QObject):
        """Marshals pipeline callbacks (background thread) onto the GUI thread.

        Emitting a signal from the pipeline thread to a slot owned by the GUI
        thread queues the call safely (Qt AutoConnection), so the dashboards are
        only ever touched on the GUI thread.
        """

        detection = pyqtSignal(object)
        review = pyqtSignal(object)
        error = pyqtSignal(str)
        db_insert = pyqtSignal(object)

    bridge = _EventBridge()

    # Assemble the camera pipeline(s) with the bridge-backed callbacks, selected
    # from the configured ``cameras.*`` entries (one pipeline per camera). Cameras share the detector/OCR/gate/repos and emit
    # onto the same bridge, so the Guard_Dashboard sees a unified event stream.
    camera_pipelines = build_camera_pipelines(
        config,
        detector,
        ocr_engine,
        normalizer,
        access_controller,
        on_event=bridge.detection.emit,
        on_manual_review=bridge.review.emit,
        on_error=bridge.error.emit,
        on_db_insert=bridge.db_insert.emit,
        detector_factory=lambda: _build_loaded_detector(config),
    )
    primary = next(
        (cp for cp in camera_pipelines if cp.is_primary), camera_pipelines[0]
    )

    # A guard-permitted guest marks its track resolved on the aggregator of the
    # camera that surfaced it; resolve on whichever aggregator holds the track so
    # dual-camera guests are not re-surfaced/re-processed.
    def _resolve_track(track_id: int) -> None:
        for cp in camera_pipelines:
            if cp.track_aggregator.is_tracked(track_id):
                cp.track_aggregator.mark_resolved(track_id)
                return
        # Unknown track (e.g. aged out): resolve on every aggregator so a late
        # grant is never lost.
        for cp in camera_pipelines:
            cp.track_aggregator.mark_resolved(track_id)

    # A guard-permitted INBOUND guest is remembered in the shared recent-entry
    # registry (same-pass reconciliation, Req 6.2, 6.3), so the outbound camera's
    # brief glimpse of the entering car is not treated as the guest's exit. Times
    # are time.monotonic(), matching the pipelines' default clock.
    recent_entries = next(
        (cp.recent_entries for cp in camera_pipelines if cp.recent_entries is not None),
        None,
    )

    def _record_guest_entry(normalized_plate: str) -> None:
        if recent_entries is not None:
            recent_entries.record_entry(normalized_plate, time.monotonic())

    guard_dashboard = GuardDashboard(
        gate,
        event_log_repo,
        normalizer,
        config=config,
        image_store=image_store,
        environment_label=environment_label,
        camera_id=camera_id,
        # The primary pane renders the primary (inbound) camera feed; in
        # dual-camera mode every other camera gets its own live pane.
        frame_provider=primary.pipeline.latest_feed,
        primary_feed_title=(
            f"Live Feed - {primary.label.title()}"
            if len(camera_pipelines) > 1
            else "Live Feed"
        ),
        extra_feeds=[
            (f"Live Feed - {cp.label.title()}", cp.pipeline.latest_feed)
            for cp in camera_pipelines
            if cp is not primary
        ],
        on_resolve_track=_resolve_track,
        on_guest_entry=_record_guest_entry,
    )

    bridge.detection.connect(guard_dashboard.on_detection)
    bridge.review.connect(
        lambda ev: guard_dashboard.surface_event(
            ev, getattr(ev, "manual_review_reason", None)
        )
    )

    bridge.error.connect(guard_dashboard.show_error)
    bridge.db_insert.connect(guard_dashboard.show_db_insert)

    guard_dashboard.show()

    # Start polling the primary pipeline's latest frame so the live feed renders
    # continuously at >= the configured min fps (Req 12.1).
    guard_dashboard.start_feed()

    # Run each pipeline's blocking ingest loop on its own background daemon
    # thread so the Qt event loop stays responsive and the two cameras ingest
    # independently; stop them all cleanly when the app quits.
    pipeline_threads: list[threading.Thread] = []
    for cp in camera_pipelines:
        thread = threading.Thread(
            target=cp.pipeline.start,
            name=f"detection-pipeline-{cp.label}",
            daemon=True,
        )
        app.aboutToQuit.connect(cp.pipeline.stop)
        thread.start()
        pipeline_threads.append(thread)

    logger.info(
        "ANPR Autogate System started with %d camera pipeline(s); entering Qt "
        "event loop.",
        len(camera_pipelines),
    )
    exit_code = app.exec_()
    for cp in camera_pipelines:
        cp.pipeline.stop()
    for thread in pipeline_threads:
        thread.join(timeout=5.0)
    return exit_code


if __name__ == "__main__":
    import sys

    try:
        sys.exit(main())
    except StartupError as error:
        logging.getLogger(__name__).error("Startup aborted: %s", error)
        sys.exit(1)
