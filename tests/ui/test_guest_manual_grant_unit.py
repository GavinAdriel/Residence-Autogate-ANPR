"""Unit tests for the guest manual-grant tagging on :class:`ManualGrantService`.

Guests are no longer auto-logged at detection time: the guard's Open Gate action
writes the guest's single Event_Log row. These Qt-free tests assert that the
service writes exactly one ``grant_method=MANUAL`` record, tags it with the
supplied classification (``GUEST`` for a guard-permitted guest), and carries the
normalized guard/best-read plate.
"""

from __future__ import annotations

from typing import Optional

import pytest

from anpr.core.models import (
    Classification,
    EventRecord,
    GateResult,
    GrantMethod,
)
from anpr.core.normalizer import PlateNormalizer
from anpr.ui.guard_dashboard import ManualGrantService


class FakeGate:
    """Gate that reports a canned success/failure and counts open calls."""

    def __init__(self, *, success: bool = True, detail: str = "") -> None:
        self._success = success
        self._detail = detail
        self.open_calls: list[str] = []

    def open_gate(self, event_id: str) -> GateResult:
        self.open_calls.append(event_id)
        return GateResult(success=self._success, detail=self._detail)


class CountingEventLogRepository:
    """Event-log repo that counts and retains every appended record."""

    def __init__(self) -> None:
        self.records: list[EventRecord] = []

    def append(self, record: EventRecord) -> int:
        self.records.append(record)
        record.log_id = len(self.records)
        return record.log_id


def _service(gate: Optional[FakeGate] = None, log=None) -> tuple:
    gate = gate or FakeGate(success=True)
    log = log or CountingEventLogRepository()
    service = ManualGrantService(gate, log, PlateNormalizer())
    return service, gate, log


@pytest.mark.unit
def test_guest_manual_grant_writes_one_guest_tagged_record() -> None:
    """A guard-permitted guest writes exactly one MANUAL row tagged GUEST."""
    service, gate, log = _service()

    result = service.record_manual_grant(
        "b 1234 cd", classification=Classification.GUEST
    )

    assert result.gate_success is True
    assert result.recorded is True
    assert len(gate.open_calls) == 1
    assert len(log.records) == 1
    record = log.records[0]
    assert record.grant_method is GrantMethod.MANUAL
    assert record.classification is Classification.GUEST
    # The guard/best-read plate is normalized onto the record (Req 12.5).
    assert record.normalized_plate == "B1234CD"
    assert record.guard_plate == "B1234CD"


@pytest.mark.unit
def test_manual_grant_without_classification_leaves_it_unset() -> None:
    """A plain manual grant (no selected guest) leaves classification None."""
    service, _gate, log = _service()

    service.record_manual_grant("B1234CD")

    assert log.records[0].classification is None


@pytest.mark.unit
def test_guest_manual_grant_not_written_on_gate_failure() -> None:
    """A failed gate writes no guest row even when a classification is given."""
    service, gate, log = _service(gate=FakeGate(success=False, detail="jammed"))

    result = service.record_manual_grant(
        "B1234CD", classification=Classification.GUEST
    )

    assert result.gate_success is False
    assert result.recorded is False
    assert len(gate.open_calls) == 1
    assert log.records == []


# ---------------------------------------------------------------------------
# Exit_Anomaly manual permit (dual-camera-exit-correlation Req 5.4, 5.3)
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_exit_anomaly_manual_grant_writes_outbound_exit_row() -> None:
    """A guard-permitted Exit_Anomaly records an OUTBOUND EXIT row (Req 5.4)."""
    from anpr.core.models import DirectionOutcome, EventKind

    service, gate, log = _service()

    result = service.record_manual_grant(
        "B1234CD", classification=Classification.GUEST, is_exit=True
    )

    assert result.gate_success is True and result.recorded is True
    record = log.records[0]
    assert record.grant_method is GrantMethod.MANUAL
    assert record.direction is DirectionOutcome.OUTBOUND
    assert record.event_kind is EventKind.EXIT


@pytest.mark.unit
def test_plain_manual_grant_stays_manual_event_kind() -> None:
    """Without is_exit, a manual grant stays a plain MANUAL event with no direction."""
    from anpr.core.models import EventKind

    service, _gate, log = _service()

    service.record_manual_grant("B1234CD", classification=Classification.GUEST)

    record = log.records[0]
    assert record.event_kind is EventKind.MANUAL
    assert record.direction is None


@pytest.mark.unit
def test_review_label_tags_exit_anomaly_distinctly() -> None:
    """The review-queue label prefixes an Exit_Anomaly distinctly (Req 5.3)."""
    from anpr.core.models import DetectionEvent
    from anpr.ui.guard_dashboard import EXIT_ANOMALY_TAG, _review_label

    normal = DetectionEvent(normalized_plate="B1CD", manual_review_reason="low conf")
    anomaly = DetectionEvent(
        normalized_plate="B1CD",
        manual_review_reason="Keluar tanpa tiket masuk yang cocok.",
        is_exit_anomaly=True,
    )

    assert not _review_label(normal, None).startswith(EXIT_ANOMALY_TAG)
    assert _review_label(anomaly, None).startswith(EXIT_ANOMALY_TAG)


# ---------------------------------------------------------------------------
# A guard-permitted exit closes the plate's open entry (best effort)
# ---------------------------------------------------------------------------
class _ClosingLog(CountingEventLogRepository):
    def __init__(self, open_entry=None, fail_close: bool = False) -> None:
        super().__init__()
        self._open_entry = open_entry
        self._fail_close = fail_close
        self.close_calls: list[tuple[int, int]] = []

    def append(self, record):  # type: ignore[override]
        super().append(record)
        record.log_id = 99
        return 99

    def find_open_entry(self, normalized_plate: str):
        return self._open_entry

    def close_entry(self, entry_log_id: int, closed_by_log_id: int) -> int:
        if self._fail_close:
            raise RuntimeError("db hiccup")
        self.close_calls.append((entry_log_id, closed_by_log_id))
        return 1


def _open_entry_stub():
    from types import SimpleNamespace

    return SimpleNamespace(log_id=10)


@pytest.mark.unit
def test_permitted_exit_closes_open_entry() -> None:
    log = _ClosingLog(open_entry=_open_entry_stub())
    service, _gate, _ = _service(log=log)

    result = service.record_manual_grant(
        "B1234XYZ", classification=Classification.GUEST, is_exit=True
    )

    assert result.recorded is True
    assert log.close_calls == [(10, 99)]


@pytest.mark.unit
def test_permitted_exit_close_failure_does_not_fail_grant() -> None:
    log = _ClosingLog(open_entry=_open_entry_stub(), fail_close=True)
    service, _gate, _ = _service(log=log)

    result = service.record_manual_grant(
        "B1234XYZ", classification=Classification.GUEST, is_exit=True
    )

    assert result.gate_success is True
    assert result.recorded is True
