"""Dispatch deadline reports and independent diagnostic evidence."""
from dataclasses import dataclass
from itertools import count
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Condition, Thread, TIMEOUT_MAX
from time import monotonic


def load_profiles():
    path = Path(__file__).resolve().parents[1] / "config" / "exception_detection.json"
    return json.loads(path.read_text())


@dataclass(frozen=True)
class Deadline:
    code: str
    name: str
    instance_id: int
    entered_s: float
    timeout_s: float
    waiting_for: str

    @property
    def expires_s(self):
        return self.entered_s + self.timeout_s


@dataclass(frozen=True)
class ExceptionReport:
    code: str
    scope: str
    instance_id: int
    state: str
    state_instance_id: int
    entered_s: float
    deadline_s: float | None
    detected_s: float
    reported_s: float
    elapsed_s: float
    timeout_s: float | None
    waiting_for: str
    clock: str
    kind: str = "Exception"
    cause: str = "unknown"
    exception_name: str | None = None
    evidence: dict | None = None
    action_name: str | None = None
    action_instance_id: int | None = None
    action_deadline_s: float | None = None


class ExceptionMonitor:
    """Transitions publish expectations. Only this thread emits Exception reports."""

    def __init__(self, profile, *, clock=monotonic, simulated=False):
        self.profile = profile
        for limits in (profile["states"], profile["actions"]):
            for name, (seconds, event) in limits.items():
                if (type(seconds) not in (int, float) or not math.isfinite(seconds)
                        or not 0 < seconds <= TIMEOUT_MAX or not isinstance(event, str) or not event):
                    raise ValueError(f"Invalid exception deadline for {name}")
        self.clock = clock
        self.simulated = simulated
        self.reports = SimpleQueue()
        self._condition = Condition()
        self._ids = count(1)
        self._state = self._action = None
        self._expired = set()
        self._state_signals = set()
        self._evidence = {}
        self._pending = []
        self._closed = False
        self._thread = Thread(target=self._run, name="exception-detection", daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        with self._condition:
            if not self._closed:
                self._collect_due(self.clock())
                self._closed = True
                self._condition.notify_all()
        self._thread.join()

    def transition(self, state, action=None, *, reset=False, state_timeout_s=None):
        """Register each state entry. Keep the action deadline through child entries."""
        with self._condition:
            if self._closed:
                raise RuntimeError("Exception monitor is closed")
            now = self.clock()
            new_state = self._new("STATE_TIMEOUT", state, now, "states", state_timeout_s)
            previous_action = self._action.name if self._action else None
            replace_action = reset or action != previous_action
            new_action = (self._new("ACTION_TIMEOUT", action, now, "actions")
                          if replace_action and action is not None else None)
            self._collect_due(now)
            if self._state:
                self._expired.discard(self._state.instance_id)
                self._evidence.pop(self._state.instance_id, None)
            self._state_signals.clear()
            if replace_action:
                if self._action:
                    self._expired.discard(self._action.instance_id)
                    self._evidence.pop(self._action.instance_id, None)
                self._action = new_action
            self._state = new_state
            self._condition.notify_all()

    def annotate(self, *, action=False, **evidence):
        """Attach supporting facts without changing the expiry time."""
        with self._condition:
            scope = self._action if action else self._state
            if scope is not None and scope.instance_id not in self._expired:
                self._evidence.setdefault(scope.instance_id, {}).update(evidence)

    def signal(self, name, **evidence):
        """Queue an evidence-based exception once per state instance."""
        with self._condition:
            state = self._state
            if self._closed or state is None or name in self._state_signals:
                return
            self._state_signals.add(name)
            self._pending.append((state, state, self._action, self.clock(), name, evidence))
            self._condition.notify_all()

    def synchronize(self):
        """For stepped simulation, publish reports due at the current simulation time."""
        with self._condition:
            if self._closed:
                return
            self._collect_due(self.clock())
            if self._pending:
                self._condition.notify_all()
                self._condition.wait_for(lambda: not self._pending or self._closed)

    def drain(self):
        reports = []
        while True:
            try:
                reports.append(self.reports.get_nowait())
            except Empty:
                return reports

    def _new(self, code, name, now, group, timeout_override=None):
        try:
            seconds, event = self.profile[group][name]
        except KeyError as error:
            raise ValueError(f"No exception deadline configured for {name}") from error
        if timeout_override is not None:
            if not math.isfinite(timeout_override) or not 0 < timeout_override <= TIMEOUT_MAX:
                raise ValueError(f"Invalid exception deadline override for {name}")
            seconds = timeout_override
        return Deadline(code, name, next(self._ids), now, seconds, event)

    def _active(self):
        return [scope for scope in (self._state, self._action)
                if scope is not None and scope.instance_id not in self._expired]

    def _collect_due(self, now):
        for scope in self._active():
            if now >= scope.expires_s:
                self._expired.add(scope.instance_id)
                self._pending.append((scope, self._state, self._action, now, None,
                                      self._evidence.pop(scope.instance_id, None)))

    def _run(self):
        with self._condition:
            while True:
                now = self.clock()
                if not self._closed:
                    self._collect_due(now)
                for scope, state, action, detected, signal, evidence in self._pending:
                    group = "states" if scope.code == "STATE_TIMEOUT" else "actions"
                    name = signal or self.profile.get("names", {}).get(group, {}).get(scope.name)
                    if name == "SCORE_ZONE_SEARCH_TIMEOUT" and evidence and evidence.get("entrance_confirmed"):
                        name = None
                    if name == "SEARCH_TIMEOUT" and scope is not state and state.name in ("approach_target", "APPROACH_PIECE"):
                        evidence = dict(evidence or {}, milestone="target_locked_waiting_for_next_phase")
                    self.reports.put(ExceptionReport(
                        signal or scope.code, scope.name, scope.instance_id, state.name, state.instance_id,
                        scope.entered_s, None if signal else scope.expires_s,
                        detected, now, detected - scope.entered_s,
                        None if signal else scope.timeout_s, scope.waiting_for,
                        "simulation" if self.simulated else "monotonic",
                        exception_name=name, evidence=evidence,
                        action_name=action.name if action else None,
                        action_instance_id=action.instance_id if action else None,
                        action_deadline_s=action.expires_s if action else None))
                if self._pending:
                    self._pending.clear()
                    self._condition.notify_all()
                if self._closed:
                    return
                remaining = min((scope.expires_s - now for scope in self._active()), default=None)
                self._condition.wait(None if self.simulated else remaining)
