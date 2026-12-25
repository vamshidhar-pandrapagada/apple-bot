"""Checks that the door and the apple only move because the arm really moves them.
uv run python -m unittest test_door"""
import unittest
from unittest import mock

import numpy as np

import door
from door import APPLE_AT, Door, Plan, Scene, attempt

REAL_BUILD = door.build


def ghost_handle(*args):
    """The same scene, except nothing can touch the handle."""
    m = REAL_BUILD(*args)
    g = m.geom("handle").id
    m.geom_contype[g] = m.geom_conaffinity[g] = 0
    return m


def ghost_apple(*args):
    """The same scene, except the fingers pass straight through the apple. The shelf still holds it."""
    m = REAL_BUILD(*args)
    for finger in ("left_finger", "right_finger", "hand"):
        body = m.body(finger).id
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == body:
                m.geom_contype[g], m.geom_conaffinity[g] = 2, 2
    for name in ("handle",):
        m.geom_contype[m.geom(name).id] |= 2
    return m


def finer_time(*args):
    m = REAL_BUILD(*args)
    m.opt.timestep = 0.001
    return m


class DoorTest(unittest.TestCase):
    def test_ordinary_door_opens_and_only_fingers_touch_it(self):
        r = attempt()
        self.assertEqual(r.outcome, "opened")
        self.assertGreater(r.angle, 70)
        self.assertEqual(r.touched_by, {"left_finger", "right_finger"})

    def test_door_stays_shut_if_the_handle_cannot_be_touched(self):
        with mock.patch("door.build", ghost_handle):
            r = attempt()
        self.assertLess(r.angle, 2)
        self.assertEqual(r.outcome, "missed")

    def test_door_does_not_open_if_the_gripper_never_closes(self):
        r = attempt(plan=Plan(close_gripper=False))
        self.assertLess(r.angle, 10)
        self.assertNotEqual(r.outcome, "opened")

    def test_grip_strength_comes_from_friction(self):
        # Two fingers can hold 2 x friction x squeeze. Try catches just inside and well outside that.
        for grip in (0.3, 0.6):
            most = 2 * grip * door.FINGER_FORCE
            self.assertEqual(attempt(Door(grip=grip, catch=0.6 * most)).outcome, "opened")
            self.assertEqual(attempt(Door(grip=grip, catch=1.3 * most)).outcome, "slipped")
        self.assertEqual(attempt(Door(grip=0.05)).outcome, "slipped")

    def test_arm_feels_the_difference_between_a_slippery_handle_and_a_stuck_door(self):
        oily, stuck = attempt(Door(grip=0.05)), attempt(Door(catch=80))
        self.assertEqual((oily.outcome, stuck.outcome), ("slipped", "slipped"))
        # Fingers can pull with at most 2 x friction x squeeze, so theory gives 4 and 48.
        self.assertAlmostEqual(oily.pull, 4, delta=2)
        self.assertAlmostEqual(stuck.pull, 48, delta=5)
        self.assertAlmostEqual(attempt().pull, Door().catch, delta=2)  # an ordinary door: just its catch

    def test_arm_feels_the_weight_of_the_apple(self):
        for mass in (0.15, 0.6):
            self.assertAlmostEqual(attempt(Door(apple_mass=mass), then="fetch").load, mass * 9.81, delta=0.5)
        self.assertLess(attempt(Door(apple_grip=0.05), then="fetch").load, 1.3)

    def test_result_does_not_depend_on_the_simulation_step(self):
        with mock.patch("door.build", finer_time):
            fine = attempt()
        self.assertEqual(fine.outcome, "opened")
        self.assertAlmostEqual(fine.angle, attempt().angle, delta=3)

    def test_robot_notices_when_it_misses_the_handle(self):
        self.assertEqual(attempt(Door(handle_error=0.08)).outcome, "missed")

    def test_apple_is_carried_out_and_nothing_but_fingers_touches_the_kitchen(self):
        r = attempt(then="fetch")
        self.assertEqual(r.apple, "fetched")
        self.assertGreater(r.apple_at[2] - APPLE_AT[2], 0.15)  # really up in the air
        self.assertLess(r.apple_at[0], -0.3)                   # really outside the cabinet
        self.assertEqual(r.bumps, set())
        self.assertEqual(r.touched_by, {"left_finger", "right_finger"})

    def test_apple_stays_on_its_shelf_if_the_fingers_cannot_touch_it(self):
        with mock.patch("door.build", ghost_apple):
            r = attempt(then="fetch")
        self.assertEqual((r.outcome, r.apple), ("opened", "missed"))
        self.assertLess(abs(np.subtract(r.apple_at, APPLE_AT)).max(), 0.005)

    def test_apple_grip_comes_from_friction(self):
        # Two fingers hold 2 x friction x squeeze. Try weights just inside and well outside that.
        for grip in (0.3, 0.5):
            most = 2 * grip * door.GENTLE / 9.81
            for share, expected in ((0.6, "fetched"), (1.3, "dropped")):
                r = attempt(Door(apple_grip=grip, apple_mass=share * most), then="fetch")
                self.assertEqual(r.apple, expected)
                self.assertEqual(r.apple_at[2] - APPLE_AT[2] > 0.15, expected == "fetched")  # it knows the truth

    def test_robot_notices_when_there_is_no_apple_where_it_reached(self):
        self.assertEqual(attempt(scene=Scene(apple=(0.30, -0.06, APPLE_AT[2])), then="fetch",
                                 aim=APPLE_AT).apple, "missed")


if __name__ == "__main__":
    unittest.main()
