"""Pi-order (FL, RL, FR, RR) signed PWM writes with monotonic deadlines in seconds."""
import operator
import threading
import time

BOARD_ADDRESS = 0x2B
MOTOR_REGISTER = 0x01
STOPPED = (0, 0, 0, 0)
REFRESH_S = .050
STOP_SPACING_S = .010
STOP_PASSES = 3


class Motors:
    def __init__(self, timeout, *, on_write=None):
        """on_write must be a nonblocking sink, e.g. a bounded deque's append."""
        self.timeout = timeout
        self.on_write = on_write
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.deadline = None
        self.authority_until = None
        self.expired = False
        self.error = None
        self.last = STOPPED
        self.next_write = 0.
        self.stop_repeats = 0
        self.batch = 0

    def _write(self, motor, speed, reason):
        error = None
        try:
            self.bus.write_i2c_block_data(
                BOARD_ADDRESS, MOTOR_REGISTER, [motor, int(speed < 0), abs(speed)]
            )
        except Exception as exc:
            error = str(exc)
            raise
        finally:
            if self.on_write is not None:
                try:
                    self.on_write(dict(event="motor_write", pi_monotonic_s=time.monotonic(),
                                       wheel_id=motor, pwm=speed, reason=reason, batch=self.batch,
                                       ok=error is None, error=error))
                except Exception:
                    # Logging failure must never prevent the next wheel from stopping.
                    pass

    def _zero_pass(self, reason):
        """Try every wheel even if one I2C transaction fails."""
        self.batch += 1
        failed = []
        for motor in range(4):
            try:
                self._write(motor, 0, reason)
            except Exception:
                failed.append(motor)
        return failed

    def _clear(self):
        self.deadline = self.authority_until = None
        self.last = None
        self.stop_repeats = 0

    def _stop_burst(self, reason):
        """No future tick is guaranteed on startup, errors or shutdown."""
        self._clear()
        pending = set(range(4))
        for i in range(STOP_PASSES):
            if i:
                time.sleep(STOP_SPACING_S)
            pending.intersection_update(self._zero_pass(reason))
        if pending:
            raise RuntimeError(f"Could not stop motors {sorted(pending)}. Switch off the car.")
        self.last = STOPPED

    def _stop(self, reason):
        self._clear()
        failed = self._zero_pass(reason)
        if failed:
            raise RuntimeError(f"Stop write failed for motors {failed}")
        self.last = STOPPED
        self.stop_repeats = STOP_PASSES - 1
        self.next_write = time.monotonic() + STOP_SPACING_S

    def _check_expiry(self, now):
        if self.deadline is None:
            return False
        authority = self.authority_until
        if authority is not None and now >= authority and authority <= self.deadline:
            # Revoked input can be replaced by a new, explicitly authorized command.
            self._stop("expired")
            return True
        if now >= self.deadline:
            self.expired = True
            self._stop("expired")
            return True
        return False

    def _service(self, pwm=None, deadline=None):
        """Under the bus lock. A watchdog tick (pwm=None) may never renew a lease."""
        now = time.monotonic()
        self._check_expiry(now)
        if pwm is not None and not self.expired:
            if pwm == STOPPED or (deadline is not None and not now < deadline):
                if self.last != STOPPED:
                    self._stop("stop" if pwm == STOPPED else "expired")
                    return
            else:
                self.deadline = now + self.timeout
                self.authority_until = deadline
                self.stop_repeats = 0

        if self.deadline is None:
            if self.stop_repeats and now >= self.next_write:
                failed = self._zero_pass("stop_repeat")
                if failed:
                    raise RuntimeError(f"Stop retry failed for motors {failed}")
                self.stop_repeats -= 1
                self.next_write = time.monotonic() + STOP_SPACING_S
            return

        target = self.last if pwm is None else pwm
        changed = target != self.last
        if not changed and now < self.next_write:
            return
        self.batch += 1
        for motor, speed in enumerate(target):
            # A delayed bus transaction can cross a deadline partway through a batch.
            if self._check_expiry(time.monotonic()):
                return
            if self.done.is_set():
                self._stop("shutdown")
                return
            self._write(motor, speed, "command" if changed else "refresh")
        self.last = target
        self.next_write = now + REFRESH_S
        self._check_expiry(time.monotonic())

    def _fault(self, error):
        # A partial command invalidates the cached state, even if it was all zero.
        self.error = error
        try:
            self._stop_burst("fault")
        except Exception as stop_error:
            self.error = stop_error
        finally:
            self.last = None

    def __enter__(self):
        import smbus

        self.bus = smbus.SMBus(1)
        try:
            self._stop_burst("startup")
            self.watchdog = threading.Thread(target=self.watch, name="pwm-watchdog", daemon=True)
            self.watchdog.start()
        except BaseException:
            self.bus.close()
            raise
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.done.is_set():
            return
        self.done.set()
        self.watchdog.join()
        with self.lock:
            try:
                self._stop_burst("shutdown")
            finally:
                self.bus.close()

    def watch(self):
        while not self.done.wait(STOP_SPACING_S):
            with self.lock:
                if self.done.is_set() or self.error is not None:
                    return
                try:
                    self._service()
                except Exception as error:
                    self._fault(error)
                    return

    def check_health(self):
        if self.error is not None:
            raise RuntimeError(str(self.error)) from self.error
        if self.expired:
            raise RuntimeError("motor command expired")

    def apply(self, pwm, *, deadline=None):
        """Submit a fresh four-wheel command. deadline is an absolute monotonic time."""
        with self.lock:
            if self.done.is_set():
                raise RuntimeError("motor controller closed")
            if self.error is None:
                try:
                    pwm = tuple(map(operator.index, pwm))
                    if len(pwm) != 4 or any(abs(x) > 255 for x in pwm):
                        raise ValueError("Expected four signed integer PWM values in [-255, 255]")
                    self._service(pwm, deadline)
                except Exception as error:
                    self._fault(error)
            self.check_health()
            return self.last
