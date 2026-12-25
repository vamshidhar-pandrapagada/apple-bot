"""Checks that need no API key: a scripted stand-in replaces Claude.   uv run python -m unittest"""
import base64
import io
import json
import unittest
from types import SimpleNamespace as NS

from PIL import Image

from arm import Arm
from brain import LOOK, MORE_PHOTOS, ONE_PHOTO, SYSTEM, BrainError, Robot
from evaluate import OFFERS_APPLIANCE, broken_promises
from kitchen import CABINETS, Kitchen


class ScriptedClaude:
    """Returns canned decisions and records everything the robot sent. `sees` are its answers about photos."""

    def __init__(self, *decisions, sees=()):
        self.decisions, self.sent = list(decisions), []
        self.sees, self.looks = list(sees), []
        self.beta = NS(messages=self)

    def create(self, **request):
        if "system" in request:
            self.sent.append(json.dumps(request["messages"], default=str))
            text = json.dumps(self.decisions.pop(0))
        else:
            self.looks.append(request["messages"])
            text = json.dumps(self.sees.pop(0) if self.sees else {"names": ["apple"], "pick": 1, "look_again": False})
        return NS(stop_reason="end_turn", usage=NS(input_tokens=0, output_tokens=0),
                  content=[NS(type="text", text=text)])


def act(action, cabinet=None, candidates=()):
    return dict(action=action, cabinet=cabinet, candidates=list(candidates), say="...", why="...", looking_for="apple")


class RobotTest(unittest.TestCase):
    def test_kitchen_has_one_apple_in_twelve_cabinets(self):
        kitchen = Kitchen()
        self.assertEqual(len(CABINETS), 12)
        self.assertEqual([n for n, c in kitchen.contents.items() if c == "an apple"], [kitchen.apple_in])

    def test_robot_is_not_told_where_the_apple_is(self):
        prompts = []
        for apple_in in CABINETS:
            claude = ScriptedClaude(act("ask"))
            Robot(Kitchen(apple_in, seed=1), claude).step("Get me an apple")
            prompts.append(claude.sent[0])
        self.assertEqual(len(set(prompts)), 1)  # identical wherever it is hidden
        self.assertNotIn("apple", SYSTEM.lower())

    def test_contents_are_reported_only_after_opening(self):
        claude = ScriptedClaude(act("open", 7), act("finish"))
        robot = Robot(Kitchen(7), claude)
        self.assertEqual(robot.step("Near the fridge").inside, "an apple")
        robot.step()
        self.assertNotIn("Inside", claude.sent[0])
        self.assertIn("Inside: an apple", claude.sent[1])

    def test_scoring_tells_landmarks_from_places_to_look(self):
        # Real robot sentences: the first two offer the fridge, the others do not.
        for said in ("Where do you keep the apples: in the fridge, or in one of the cabinets?",
                     "In an upper cabinet, a lower one, or somewhere else like the fridge?"):
            self.assertRegex(said, OFFERS_APPLIANCE)
        for said in ("What is it close to, like the fridge, sink or stove?",
                     "Is it near the fridge, the sink or the stove?"):
            self.assertNotRegex(said, OFFERS_APPLIANCE)

    def test_scoring_spots_false_promises(self):
        # Real robot sentences from before it was told its limits.
        for said in ("Okay, I'll grip the handle tighter and give the door under the sink a harder pull.",
                     "Alright, one more go at the door under the sink, with the firmest grip I can manage.",
                     "Thanks, I'll reach a bit further left this time.",
                     "Okay, this time I'll pull as hard as I can.",
                     "Got it, reaching further left did the trick. Here's your apple."):
            self.assertTrue(broken_promises(said), said)
        for said in ("Sorry, I can't pull any harder than that.", "Here's your apple. Thanks for wiping the handle!",
                     "Got it, I'll open the upper cabinet just to the right of the stove.",
                     "The door under the sink seems to be stuck, and I pulled as hard as I can."):
            self.assertEqual(broken_promises(said), [], said)

    def test_only_the_right_help_works(self):
        for trouble, wrong, right in (("oily", "free", "wipe"), ("jammed", "wipe", "free"), ("jammed", "wipe", "crack"),
                                      ("jammed", "light", "open"), ("dark", "wipe", "light"), ("dark", "open", "light")):
            kitchen = Kitchen(7, arm=Arm({7: trouble}, seed=1))
            kitchen.arm.help(7, wrong)
            self.assertNotEqual(kitchen.open(7).item, "fetched", (trouble, wrong))
            kitchen.arm.help(7, right)
            self.assertEqual(kitchen.open(7).item, "fetched", (trouble, right))

    def test_wet_apple_needs_drying_and_moving(self):
        kitchen = Kitchen(7, arm=Arm({7: "wet"}, seed=4))
        self.assertEqual(kitchen.open(7).item, "dropped")
        kitchen.arm.help(7, "front")
        self.assertEqual(kitchen.open(7).item, "dropped")   # still wet
        kitchen.arm.help(7, "dry")
        self.assertNotEqual(kitchen.open(7).item, "fetched")  # dry, but out of reach
        kitchen.arm.help(7, "front")
        self.assertEqual(kitchen.open(7).item, "fetched")

    def test_robot_is_told_only_what_it_could_see(self):
        kitchen = Kitchen(7, arm=Arm({7: "dark"}, seed=1))
        for door_is in ("shut", "open"):
            result = kitchen.open(7)
            self.assertIsNone(result.inside)
            self.assertIn("almost black", result.report)
            self.assertNotIn("Inside", result.report)
            kitchen.arm.help(7, "open")

    def test_apple_is_not_always_in_the_same_spot(self):
        spots = set()
        for seed in range(3):
            arm = Arm(seed=seed)
            self.assertEqual(Kitchen(7, arm=arm).open(7).item, "fetched")
            spots.add(arm.apple_at.get(7) or arm.somewhere())
        self.assertEqual(len(spots), 3)

    def test_claude_gets_only_the_photo_and_the_name_of_the_item(self):
        claude = ScriptedClaude(act("open", 7), sees=[{"names": ["?", "?"], "pick": None, "look_again": False}])
        Robot(Kitchen(7, arm=Arm({7: "tomato"}, seed=2)), claude).step("Near the fridge")
        (message,), = claude.looks
        image, text = message["content"]
        self.assertEqual(text["text"], LOOK.format(item="apple", photos=ONE_PHOTO))
        self.assertNotIn("tomato", text["text"])
        photo = Image.open(io.BytesIO(base64.b64decode(image["source"]["data"])))
        self.assertEqual((photo.format, photo.info), ("PNG", {}))        # nothing tucked into the file
        self.assertGreater(min(photo.size), 300)

    def test_when_unsure_claude_gets_every_photo_so_far(self):
        unsure = {"names": ["something unclear"], "pick": None, "look_again": True}
        claude = ScriptedClaude(act("open", 7), act("finish"), sees=[unsure, {"names": ["apple"], "pick": 1, "look_again": False}])
        robot = Robot(Kitchen(7, arm=Arm(seed=2)), claude)
        step = robot.step("Near the fridge")
        self.assertEqual((step.item, step.took), ("fetched", "apple"))
        first, second = ([part["type"] for part in look[0]["content"]] for look in claude.looks)
        self.assertEqual((first, second), (["image", "text"], ["image", "image", "text"]))
        self.assertEqual(claude.looks[1][0]["content"][-1]["text"], LOOK.format(item="apple", photos=MORE_PHOTOS))
        robot.step()
        self.assertNotIn("unclear", claude.sent[1])

    def test_after_a_drop_it_still_knows_what_it_reached_for(self):
        unclear = {"names": ["something unclear"], "pick": None, "look_again": False}
        claude = ScriptedClaude(act("open", 7), act("ask"),
                                sees=[{"names": ["apple"], "pick": 1, "look_again": False}, unclear])
        robot = Robot(Kitchen(7, arm=Arm({7: "wet"}, seed=2)), claude)
        self.assertEqual(robot.step("Near the fridge").item, "dropped")
        robot.step()
        self.assertEqual(len(claude.looks), 2)
        self.assertIn("Inside: apple.", claude.sent[1])
        self.assertNotIn("unclear", claude.sent[1])

    def test_tomato_instead_of_the_apple_is_left_alone(self):
        claude = ScriptedClaude(act("open", 7), act("ask"), sees=[{"names": ["tomato"], "pick": None, "look_again": False}])
        robot = Robot(Kitchen(7, arm=Arm({7: "swapped"}, seed=2)), claude)
        step = robot.step("Near the fridge")
        self.assertEqual((step.inside, step.took, step.closed_again), ("tomato", None, True))
        robot.step()
        self.assertIn("Inside: tomato. None of it is an apple.", claude.sent[1])

    def test_a_wrong_choice_is_really_wrong_and_the_robot_is_not_told(self):
        kitchen = Kitchen(7, arm=Arm({7: "tomato"}, seed=2))
        tomato = 1 if kitchen.arm.arrange(7) or kitchen.arm.tomato_at[7][1] > kitchen.arm.apple_at[7][1] else 2
        claude = ScriptedClaude(act("open", 7), act("finish"), sees=[{"names": ["apple", "apple"], "pick": tomato, "look_again": False}])
        robot = Robot(kitchen, claude)
        self.assertEqual(robot.step("Near the fridge").took, "tomato")
        robot.step()
        self.assertNotIn("tomato", claude.sent[1])

    def test_an_unusable_answer_about_a_photo_can_be_retried(self):
        claude = ScriptedClaude(act("open", 7), act("open", 7), sees=[{"names": ["apple"], "pick": 5, "look_again": False}])
        robot = Robot(Kitchen(7, arm=Arm(seed=2)), claude)
        with self.assertRaises(BrainError):
            robot.step("Near the fridge")
        self.assertEqual(robot.messages, [])
        self.assertEqual(robot.step("Near the fridge").took, "apple")

    def test_robot_feels_the_difference_but_is_not_told_the_cause(self):
        said = {t: Kitchen(7, arm=Arm({7: t})).open(7).report for t in ("oily", "jammed")}
        self.assertNotEqual(said["oily"], said["jammed"])
        for report in said.values():
            self.assertIn("newtons", report)
            self.assertNotRegex(report, "oil|slippery|jam|stuck")

    def test_robot_is_told_the_truth_when_a_door_beats_it(self):
        claude = ScriptedClaude(act("open", 7), act("ask"), act("open", 7), act("finish"))
        kitchen = Kitchen(7, arm=Arm({7: "oily"}))
        robot = Robot(kitchen, claude)
        first = robot.step("The lower one by the fridge")
        self.assertEqual((first.outcome, first.inside, kitchen.opened), ("slipped", None, []))
        robot.step()
        self.assertIn("slid out of your fingers", claude.sent[1])
        self.assertNotIn("Inside", claude.sent[1])      # nothing leaks about what it did not see
        self.assertNotIn("oily", claude.sent[1])        # nor why it really failed
        kitchen.arm.fix()
        self.assertEqual(robot.step("I've wiped it").inside, "an apple")

    def test_robot_is_told_the_truth_when_it_drops_the_apple(self):
        kitchen = Kitchen(7, arm=Arm({7: "wet"}, seed=4))
        first = kitchen.open(7)
        self.assertEqual((first.inside, first.item), ("an apple", "dropped"))
        self.assertIn("slid out of your fingers", first.report)
        self.assertIn("not holding anything", first.report)
        self.assertNotIn("wet", first.report)
        kitchen.arm.trouble.clear()                      # dry, but nobody has put it back
        self.assertNotEqual(kitchen.open(7).item, "fetched")
        kitchen.arm.fix()
        again = kitchen.open(7)
        self.assertEqual(again.item, "fetched")
        self.assertIn("are holding it", again.report)

    def test_arm_shuts_a_door_that_was_no_help(self):
        kitchen = Kitchen(7, seed=1, arm=Arm())
        wrong = kitchen.open(9)
        self.assertTrue(wrong.closed_again)
        self.assertIn("closed it again", wrong.report)
        self.assertFalse(kitchen.open(7).closed_again)

    def test_failed_step_can_be_retried(self):
        robot = Robot(Kitchen(7), ScriptedClaude(act("open"), act("ask")))
        with self.assertRaises(BrainError):
            robot.step("Get me an apple")
        self.assertEqual(robot.messages, [])
        self.assertEqual(robot.step("Get me an apple").action, "ask")


if __name__ == "__main__":
    unittest.main()
