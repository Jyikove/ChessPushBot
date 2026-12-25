"""Exercise the physical robot controller without opening any devices."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

from chessbot.observations import Observation, Piece
from chessbot.policy import Reactive
from chessbot.runtime import Runtime
from chessbot.watchdog import ExceptionMonitor, load_profiles


class ReactiveRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((SCRIPTS / "config/policy.json").read_text())
        self.now = 0.


    def test_reactive_outbound_switch_limit_and_fresh_search_after_loss(self):
        reactive = Reactive(self.config)
        reactive.state, reactive.zero = "SEARCH_PIECE", 0.
        first, second, third, fourth = (
            Piece((x - .02, .38, x + .02, .45), .9, distance)
            for x, distance in ((.12, .5), (.35, .7), (.60, .9), (.85, 1.1))
        )

        def step(t, *pieces):
            reactive.step(Observation(t, 0., 0., pieces, None, ()), allow_stall=False)

        step(0., first)
        step(.2, first, second)
        step(.4, second, third)
        step(.6, third, fourth)
        self.assertIs(reactive.last_target, third)
        self.assertEqual(reactive.target_switches, 2)
        step(.8, fourth)
        self.assertIs(reactive.last_target, third)
        step(1.3, fourth)
        self.assertEqual(reactive.state, "SEARCH_PIECE")
        self.assertIsNone(reactive.target)
        step(1.5, fourth)
        self.assertEqual(reactive.state, "APPROACH_PIECE")
        self.assertIs(reactive.last_target, fourth)
        self.assertEqual(reactive.target_switches, 0)

    def test_reactive_return_deadline_survives_target_and_entry_state_changes(self):
        reactive = Reactive(self.config)
        reactive.zero = 0.
        obs = lambda t: Observation(t, 0., 0., (), None, ())
        reactive.transition("FIND_SCORE_ZONE", obs(1.), "start_return")
        reactive.transition("RETURN_COLLECT_PIECE", obs(9.), "pick_up")
        reactive.transition("FIND_SCORE_ZONE", obs(14.), "resume_return")
        reactive.transition("ALIGN_SCORE_ZONE", obs(17.), "entry_seen")
        backoff = reactive.step(obs(19.1), allow_stall=False)
        self.assertEqual(reactive.state, "STALL_ESCAPE")
        self.assertEqual(reactive.events[-1]["reason"], "action_deadline_expired")
        self.assertLess(backoff[0], 0.)

    def test_reactive_reports_no_piece_and_no_goal_through_runtime_hook(self):
        controller = Runtime(self.config, None, None, 1., 1., False)
        profile = load_profiles()["reactive"]
        with ExceptionMonitor(profile, clock=lambda: self.now, simulated=True) as monitor:
            def reports_at(now):
                self.now = now
                monitor.synchronize()
                return monitor.drain()

            controller.bind_exception_monitor(monitor)
            controller.policy.zero = 0.
            obs = SimpleNamespace(time=0., yaw=0., pieces=(), zone=None, start_zone=None)
            controller.policy.transition("SEARCH_PIECE", obs, "test_no_piece")
            [report] = reports_at(8.)
            self.assertEqual(report.waiting_for, "target_visible")

            obs.time = 8.
            controller.policy.transition("FIND_SCORE_ZONE", obs, "test_no_visible_goal")
            self.now = obs.time = 14.
            controller.policy.transition("RETURN_COLLECT_PIECE", obs, "test_retry")
            self.now = obs.time = 20.
            controller.policy.transition("FIND_SCORE_ZONE", obs, "test_retry")
            [report] = reports_at(26.)
            self.assertEqual((report.code, report.scope, report.state),
                             ("ACTION_TIMEOUT", "return_to_zone", "FIND_SCORE_ZONE"))
