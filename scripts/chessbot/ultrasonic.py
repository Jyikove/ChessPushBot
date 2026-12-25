"""Poll the Raspbot front ultrasonic module for console telemetry."""
import threading
import time

from .motor import BOARD_ADDRESS

SONAR_SWITCH = 0x07
DISTANCE_LOW = 0x1A
DISTANCE_HIGH = 0x1B


class Ultrasonic(threading.Thread):
    def __init__(self, bus, lock):
        super().__init__(name="ultrasonic-telemetry", daemon=True)
        self.bus, self.lock = bus, lock
        self.stopping = threading.Event()
        self.sample = None

    def close(self):
        self.stopping.set()
        self.join()

    def observation(self, now):
        sample = self.sample
        if sample is None or now - sample[0] > .4:
            return False, None
        return True, sample[1]

    def run(self):
        enabled = False
        try:
            with self.lock:
                self.bus.write_i2c_block_data(BOARD_ADDRESS, SONAR_SWITCH, [1])
            enabled = True
            self.stopping.wait(.1)
            while not self.stopping.is_set():
                if self.lock.acquire(blocking=False):
                    try:
                        high = self.bus.read_i2c_block_data(BOARD_ADDRESS, DISTANCE_HIGH, 1)[0]
                        low = self.bus.read_i2c_block_data(BOARD_ADDRESS, DISTANCE_LOW, 1)[0]
                        distance = (high << 8) | low
                        self.sample = (time.monotonic(), distance if 100 <= distance <= 2000 else None)
                    except OSError:
                        self.sample = None
                    finally:
                        self.lock.release()
                self.stopping.wait(.1)
        except OSError:
            pass
        finally:
            self.sample = None
            if enabled:
                try:
                    with self.lock:
                        self.bus.write_i2c_block_data(BOARD_ADDRESS, SONAR_SWITCH, [0])
                except OSError:
                    pass
