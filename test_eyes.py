"""Checks that the robot really relies on what its camera sees, and can't be told or fooled.
uv run python -m unittest test_eyes"""
import random
import unittest
from unittest import mock

import numpy as np

import door
from door import APPLE_AT, Door, Scene, attempt
from eyes import Eyes, by_rule

REAL_BUILD = door.build
SHELF = float(APPLE_AT[2]) - door.APPLE_R          # height of the shelf, from the middle of the door

PAIR = Scene((0.10, -0.15, float(APPLE_AT[2])), tomato=(0.10, -0.24, float(APPLE_AT[2])))


def invisible(name):
    """The same scene, except one thing is see-through. It is still there, and still solid."""
    def build(*args):
        m = REAL_BUILD(*args)
        g = m.geom(name).id
        # A handle's mounting posts show where it is too, so hide everything on the door but its panel.
        parts = [i for i in range(m.ngeom) if m.geom_bodyid[i] == m.geom_bodyid[g] and i != m.geom("panel").id]
        m.geom_rgba[parts, 3] = 0
        return m
    return mock.patch("door.build", build)


def on_shelf(shape, height, colour, at=(0.10, -0.20)):
    return (f'<geom type="{shape}" pos="{at[0]} {at[1]} {Door().height + SHELF + height}" {colour}/>')


class EyesTest(unittest.TestCase):
    def test_finds_the_apple_wherever_it_is_put(self):
        rng = random.Random(3)
        for seed in range(6):
            at = (rng.uniform(0.05, 0.18), rng.uniform(-0.27, -0.13), float(APPLE_AT[2]))
            r = attempt(scene=Scene(at), then="fetch", seed=seed)
            self.assertLess(np.abs(np.subtract(r.seen_at, at)).max(), 0.012)
            self.assertEqual((r.apple, r.bumps), ("fetched", set()), at)

    def test_cannot_fetch_an_apple_it_cannot_see(self):
        with invisible("apple"):
            r = attempt(then="fetch")
        self.assertEqual((r.apple, r.seen_at), ("unseen", None))
        self.assertLess(np.abs(np.subtract(r.apple_at, APPLE_AT)).max(), 0.005)

    def test_does_not_touch_a_door_whose_handle_it_cannot_see(self):
        with invisible("handle"):
            r = attempt()
        self.assertEqual((r.outcome, r.touched_by), ("unseen", set()))

    def test_goes_where_its_eyes_say_even_when_they_are_wrong(self):
        real = Eyes.things

        def mistaken(eyes):
            things = real(eyes)
            for t in things:
                t.middle = t.middle + [0, 0.12, 0]
            return things
        with mock.patch.object(Eyes, "things", mistaken):
            r = attempt(scene=Scene((0.10, -0.25, float(APPLE_AT[2]))), then="fetch")
        self.assertEqual(r.apple, "missed")

    def test_finds_both_fruits_but_simple_rules_cannot_choose(self):
        counted = []

        def count(things, photos):
            counted.append(len(things))
            return by_rule(things, photos)
        r = attempt(scene=PAIR, then="fetch", choose=count)
        self.assertEqual((counted, r.apple, r.took), ([2], "unseen", None))

    def test_takes_whichever_fruit_it_is_told_to(self):
        for chosen, fruit in enumerate(("apple", "tomato")):    # left to right
            r = attempt(scene=PAIR, then="fetch", choose=lambda things, photos: (chosen, ["?", "?"], False))
            self.assertEqual((r.apple, r.took, r.bumps), ("fetched", fruit, set()))
            left = r.tomato_at if fruit == "apple" else r.apple_at
            self.assertLess(np.abs(np.subtract(left, PAIR.tomato if fruit == "apple" else PAIR.apple)).max(), 0.02)

    def unsure_until(self, enough, **kw):
        """An errand by a chooser that can't tell until it has `enough` photos, then takes the first thing."""
        sizes, said = [], []

        def choose(things, photos):
            sizes.append(len(photos))
            return (0 if len(photos) >= enough else None), ["?"] * len(things), len(photos) < enough
        r = attempt(then="fetch", choose=choose, show=lambda words, picture: said.append(words), **kw)
        return r, sizes, said

    def test_looks_from_another_side_when_unsure(self):
        for ajar in (0, 85):                                   # holding the door, and with it already open
            r, sizes, said = self.unsure_until(2, scene=PAIR, ajar=ajar)
            self.assertEqual((sizes, r.apple, r.took, r.bumps), ([1, 2], "fetched", "apple", set()), ajar)
            self.assertEqual(sum("another side" in words for words in said), 1)

    def test_gives_up_after_a_few_looks_and_shuts_the_door(self):
        r, sizes, _ = self.unsure_until(99, scene=PAIR)
        self.assertEqual((sizes, r.apple, r.took, r.bumps), ([1, 2, 3], "unseen", None, set()))
        self.assertLess(r.left_at, 2)
        self.assertLess(np.abs(np.subtract(r.apple_at, PAIR.apple)).max(), 0.02)

    def test_does_not_look_again_when_sure(self):
        sizes = []

        def choose(things, photos):
            sizes.append(len(photos))
            return None, ["tomato"], False
        r = attempt(scene=Scene(None, tomato=PAIR.tomato), then="fetch", choose=choose)
        self.assertEqual((sizes, r.apple), ([1], "unseen"))
        self.assertLess(r.left_at, 2)

    def test_another_side_really_is_another_side(self):
        """The things keep their numbers, and are seen from at least 25 degrees away."""
        at, spots, real = [], [], Eyes.look

        def look(eyes, data, rails):
            real(eyes, data, rails)
            at.append(eyes.at)
        with mock.patch.object(Eyes, "look", look), mock.patch.object(
                Eyes, "match", lambda eyes, things, match=Eyes.match: spots.append((things, match(eyes, things))) or spots[-1][1]):
            self.unsure_until(2, scene=PAIR)
        a, b = (np.subtract(PAIR.apple, p) for p in at[1:3])
        self.assertGreater(np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b))), 25)
        (things, same), = spots
        self.assertEqual(sorted(same), [0, 1])
        for n, fruit in enumerate((PAIR.apple, PAIR.tomato)):
            self.assertLess(np.linalg.norm(same[n].middle - fruit), 0.015)

    def test_nothing_else_red_or_round_is_taken_for_an_apple(self):
        red, green = 'rgba=".82 .2 .18 1"', 'rgba=".3 .6 .2 1"'
        decoys = {
            "red box": on_shelf("box", .033, f'size=".033 .033 .033" {red}'),
            "tall red bottle": on_shelf("cylinder", .11, f'size=".033 .11" {red}'),
            "big red pan": on_shelf("cylinder", .03, f'size=".11 .03" {red}', at=(0.20, -0.20)),
            "cherry": on_shelf("sphere", .012, f'size=".012" {red}'),
            "green ball": on_shelf("sphere", .033, f'size=".033" {green}'),
        }
        for name, decoy in decoys.items():
            r = attempt(scene=Scene(None, "", decoy), then="fetch")
            self.assertEqual((r.outcome, r.apple), ("opened", "unseen"), name)
            self.assertLess(r.left_at, 2, name)            # so it shut the door again

    def test_a_handle_that_moved_is_no_trouble(self):
        for error in (-0.02, 0.04):
            r = attempt(Door(handle_error=error), then="fetch")
            self.assertEqual((r.apple, r.bumps), ("fetched", set()), error)

    def test_sees_how_far_open_the_door_already_is(self):
        for ajar in (0, 20, 50, 85):
            seen = []
            with mock.patch.object(Eyes, "door_angle", autospec=True, side_effect=lambda eyes, real=Eyes.door_angle:
                                   seen.append(real(eyes)) or seen[-1]):
                attempt(ajar=ajar)
            self.assertAlmostEqual(np.degrees(seen[0]), ajar, delta=3)

    def test_copes_with_a_dim_kitchen_and_knows_when_it_is_dark(self):
        self.assertEqual(attempt(Door(light=0.3), then="fetch").apple, "fetched")
        r = attempt(Door(light=0.03), then="fetch")
        self.assertEqual((r.outcome, r.dark, r.touched_by), ("unseen", True, set()))

    def test_leaves_an_apple_it_can_see_but_not_reach(self):
        far = (0.31, -0.20, float(APPLE_AT[2]))
        r = attempt(scene=Scene(far), then="fetch")
        self.assertEqual((r.apple, r.bumps), ("beyond", set()))
        self.assertLess(np.abs(np.subtract(r.apple_at, far)).max(), 0.005)


if __name__ == "__main__":
    unittest.main()
