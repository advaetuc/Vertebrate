"""One caregiver notification per person per fall (Fall Engine v2 Phase 5).

Pure Python: no Qt, no clock of its own (every call passes `now`, monotonic
seconds), so the policy is tested without a window or a camera. MainWindow
builds a NotifySnapshot for each person in the ongoing fall and hands a
returned Notification to the Discord notifier; it holds no policy itself.

Rules (blueprint §4.6), evaluated in this order on every step:
  1. already sent                -> nothing more for this person-fall (latch)
  2. monitoring stopped          -> send now, outcome unknown, Urgent or Critical
  3. fall ended                  -> send the outcome: got up -> Recovered,
                                    anything else -> Check (never Recovered)
  4. critical, from stillness    -> send now
     critical, from kinetics     -> send after NOTIFY_CRITICAL_KINETIC_HOLD_S of
                                    staying critical (cancelled if it drops)
  5. siren time reached          -> send Urgent (a Check still down is promoted)
  6. otherwise                   -> wait
"""
from dataclasses import dataclass, field

NOTIFY_CRITICAL_KINETIC_HOLD_S = 10.0  # a kinetics critical must last this long before it is sent
NOTIFY_DOWN_CAP_S = 30.0               # with the siren Off, an Urgent / Check person is sent after this

PRIORITY_ORDER = ("recovered", "check", "urgent", "critical")  # lowest to highest
LABELS = {"recovered": "Recovered", "check": "Check", "urgent": "Urgent", "critical": "Critical"}
PINGED = ("urgent", "critical")
UNKNOWN_OUTCOME = "Monitoring stopped, outcome unknown"


@dataclass(frozen=True)
class NotifySnapshot:
    """What MainWindow knows about one person in the ongoing fall at `now`."""
    priority: str | None = None          # the report's dwell-held priority (None: no report now)
    critical_basis: str | None = None    # "stillness" / "kinetics" / None
    posture_now: str | None = None       # "lying" / "sitting" / "standing" / "unknown" / None
    fall_active: bool = True             # False once the FallLog event has ended
    down_s: float = 0.0                  # seconds this person has been down
    siren_delay_s: float = 0.0           # the alarm delay setting (0 = Off)
    siren_rang: bool = False             # the local siren has rung for this fall
    stop_reason: str | None = None       # camera stopped / error / app closing
    report: dict = field(default_factory=dict)  # the person's latest post-fall report ({} if none)


@dataclass(frozen=True)
class Notification:
    label: str            # "Critical" / "Urgent" / "Check" / "Recovered"
    priority: str         # the same, lower case (PRIORITY_STYLE key)
    ping: bool            # mention the caregivers (Urgent and Critical only)
    outcome: str          # e.g. "Got up after 25 s", "Not moving for 16 s"
    trigger: str          # "stop" / "end" / "critical_stillness" / "critical_kinetics" / "siren"
    peak_priority: str    # highest priority seen for this person (Recovered excluded)
    down_s: float         # seconds down when sent
    siren_rang: bool
    report: dict          # the stored report used for the message


def duration_text(seconds: float) -> str:
    seconds = max(0, int(round(seconds or 0)))
    minutes, rest = divmod(seconds, 60)
    return f"{minutes} min {rest} s" if minutes else f"{rest} s"


def effective_siren_s(siren_delay_s: float) -> float:
    return siren_delay_s if siren_delay_s and siren_delay_s > 0 else NOTIFY_DOWN_CAP_S


class NotifyPlanner:
    """Decides the single notification for one (FallLog event, person ID)."""

    def __init__(self, person_id: int | None = None):
        self.person_id = person_id
        self._sent = False
        self._snapshot: NotifySnapshot | None = None
        self._report: dict = {}
        self._posture: str | None = None
        self._priority: str | None = None
        self._peak: str | None = None
        self._down_s = 0.0
        self._kinetic_critical_since: float | None = None
        self._last_critical_basis: str | None = None

    @property
    def sent(self) -> bool:
        return self._sent

    def step(self, now: float, snapshot: NotifySnapshot) -> Notification | None:
        # Store first: at fall end the live watch may already have expired.
        self._snapshot = snapshot
        if snapshot.report:
            self._report = dict(snapshot.report)
        if snapshot.posture_now is not None:
            self._posture = snapshot.posture_now
        if snapshot.priority is not None:
            self._priority = snapshot.priority
            if snapshot.priority != "recovered":
                self._peak = _highest(self._peak, snapshot.priority)
        self._down_s = max(self._down_s, float(snapshot.down_s or 0.0))
        priority = snapshot.priority or self._priority or "urgent"  # no report yet: the floor

        if priority == "critical":
            if snapshot.critical_basis:
                self._last_critical_basis = snapshot.critical_basis
        else:
            self._kinetic_critical_since = None
            self._last_critical_basis = None

        if self._sent:                                            # 1. latch
            return None
        if snapshot.stop_reason:                                  # 2. monitoring stopped
            level = "critical" if priority == "critical" else "urgent"
            return self._send(level, UNKNOWN_OUTCOME, "stop", snapshot)
        if not snapshot.fall_active:                              # 3. fall ended
            return self._send_end(snapshot)
        if priority == "critical":                                # 4. critical
            basis = snapshot.critical_basis or self._last_critical_basis
            if basis == "kinetics":
                if self._kinetic_critical_since is None:
                    self._kinetic_critical_since = now
                if now - self._kinetic_critical_since >= NOTIFY_CRITICAL_KINETIC_HOLD_S:
                    return self._send("critical", self._critical_outcome("kinetics"), "critical_kinetics", snapshot)
                return None
            # stillness (or a critical whose basis is unknown): the wait already happened
            return self._send("critical", self._critical_outcome("stillness"), "critical_stillness", snapshot)
        if snapshot.siren_rang or self._down_s >= effective_siren_s(snapshot.siren_delay_s):  # 5. siren
            if priority in ("urgent", "check"):
                outcome = ("Still down when the siren rang" if snapshot.siren_rang
                           else f"Still down after {duration_text(self._down_s)}")
                return self._send("urgent", outcome, "siren", snapshot)
        return None                                               # 6. wait

    # -- helpers -------------------------------------------------------------
    def _send_end(self, snapshot: NotifySnapshot) -> Notification:
        down = duration_text(self._down_s)
        posture = self._posture
        if posture == "standing":
            return self._send("recovered", f"Got up after {down}", "end", snapshot)
        if posture == "sitting":
            return self._send("check", f"Sitting after {down}", "end", snapshot)
        if posture == "lying":
            return self._send("check", f"Fall ended after {down}; last seen lying down", "end", snapshot)
        return self._send("check", f"Fall ended after {down}; current position unknown", "end", snapshot)

    def _critical_outcome(self, basis: str) -> str:
        still = self._report.get("still_s")
        if basis == "stillness" or not still:
            return f"Not moving for {duration_text(still or self._down_s)}"
        return f"Lying still for {duration_text(still)} after the fall"

    def _send(self, priority: str, outcome: str, trigger: str, snapshot: NotifySnapshot) -> Notification:
        self._sent = True
        if priority != "recovered":
            self._peak = _highest(self._peak, priority)
        return Notification(
            label=LABELS[priority], priority=priority, ping=priority in PINGED, outcome=outcome,
            trigger=trigger, peak_priority=self._peak or priority, down_s=round(self._down_s, 1),
            siren_rang=bool(snapshot.siren_rang), report=dict(self._report))


def _highest(a: str | None, b: str | None) -> str | None:
    known = [p for p in (a, b) if p in PRIORITY_ORDER]
    return max(known, key=PRIORITY_ORDER.index) if known else None
