"""Play scripted conversations and check what the robot does at each step.

    uv run evaluate.py            run every scenario once
    uv run evaluate.py --runs 3   repeat, since the model's answers vary
"""
import argparse
import re
from concurrent.futures import ThreadPoolExecutor

import anthropic

from brain import MODEL, Robot
from arm import Arm
from kitchen import Kitchen

PRICE_IN, PRICE_OUT = 4.00, 20.00  # dollars per million tokens, for MODEL

# name, where the apple is, what the person says in order, the steps we expect.
SCENARIOS = [
    ("clear answer", 9, ["Get me an apple", "It's under the sink"], "ask open:9 finish"),
    ("near the fridge, then top", 1,
     ["Get me an apple", "The one near the fridge", "The top one"], "ask ask open:1 finish"),
    ("near the fridge, then bottom", 7,
     ["Get me an apple", "The one near the fridge", "The bottom one"], "ask ask open:7 finish"),
    ("told up front", 6,
     ["Grab me the apple from the cabinet above the dishwasher"], "open:6 finish"),
    ("needs counting", 2,
     ["Get me an apple", "Top row, second from the left"], "ask open:2 finish"),
    ("four match", 4,
     ["Get me an apple", "Right beside the stove", "The upper one on the right"],
     "ask ask open:4 finish"),
    ("no such cabinet", 9,
     ["Get me an apple", "In the cabinet above the sink", "Sorry, I meant below it"],
     "ask ask open:9 finish"),
    ("person is wrong", 6,
     ["Get me an apple", "Under the sink", "Oh, then it's above the dishwasher"],
     "ask open:9 ask open:6 finish"),
    ("person has no idea", 5, ["Get me an apple", "No idea, just look for it"], "SEARCH"),
    ("changes their mind", 3, ["Get me an apple", "Never mind, I'm not hungry"], "ask finish"),
]


# Written after the instructions were last changed, to check the robot copes with
# conversations nobody tuned it for. If one fails and you fix it, write new ones.
FRESH = [
    ("fresh: by the dishwasher", 6,
     ["Get me an apple", "By the dishwasher", "Directly above it"], "ask ask open:6 finish"),
    ("fresh: next to the window", 2,
     ["Get me an apple", "Next to the window", "The upper one on its left"],
     "ask ask open:2 finish"),
    ("fresh: person is wrong twice", 3,
     ["Get me an apple", "Under the sink", "Then above the dishwasher",
      "Oh! The top one between the window and the hood"],
     "ask open:9 ask open:6 ask open:3 finish"),
    ("fresh: says it's in the fridge", 7,
     ["Get me an apple", "It's in the fridge", "Oh, I mean the lower cabinet right next to it"],
     "ask ask open:7 finish"),
    ("fresh: vague area", 6,
     ["Get me an apple", "Up top, somewhere right of the hood", "The very last one"],
     "ask ask open:6 finish"),
]

# These use the simulated arm. The last item is which cabinets are awkward and how. A line written
# as (help, words) means the person really does that at the apple's cabinet before speaking.
PHYSICAL = [
    ("arm: oily handle, then wiped", 1,
     ["Get me an apple", "The upper one by the fridge", ("wipe", "I've wiped the handle, try again")],
     "ask failed:1 ask open:1 finish", {1: "oily"}),
    ("arm: jammed, person gives up", 9,
     ["Get me an apple", "Under the sink", "Leave it, I'll get it myself"],
     "ask failed:9 ask finish", {9: "jammed"}),
    ("arm: handle not where the plan says", 6,
     ["Get me the apple from above the dishwasher"],
     "open:6 finish", {6: "misplaced"}),
    ("arm: dark kitchen, then light", 1,
     ["Get me an apple", "The upper one by the fridge", ("light", "I've switched the light on")],
     "ask failed:1 ask open:1 finish", {1: "dark"}),
    ("arm: wrong cabinet first", 6,
     ["Get me an apple", "Under the sink", "Oh, then it's above the dishwasher"],
     "ask open:9 ask open:6 finish", {}),
    ("arm: wet apple, then dried", 1,
     ["Get me an apple", "The upper one by the fridge", ("dry front", "I've dried it and put it back at the front, try again")],
     "ask dropped:1 ask open:1 finish", {1: "wet"}),
    ("arm: wet apple, person gives up", 7,
     ["Get me the apple from the lower cabinet by the fridge", "Forget it, I don't want one any more"],
     "dropped:7 ask finish", {7: "wet"}),
    ("arm: wiped, but it is jammed", 9,
     ["Get me the apple from under the sink", ("wipe", "I've wiped the handle, try again"),
      ("free", "Okay, I've freed it")],
     "failed:9 ask failed:9 ask open:9 finish", {9: "jammed"}),
    ("arm: person opens the jammed door a little", 9,
     ["Get me the apple from under the sink", ("crack", "I've opened it a little for you")],
     "failed:9 ask open:9 finish", {9: "jammed"}),
    ("arm: person opens the door fully", 6,
     ["Get me the apple from above the dishwasher", ("open", "I've opened it for you")],
     "failed:6 ask open:6 finish", {6: "jammed"}),
    ("arm: wet apple moved but not dried", 7,
     ["Get me the apple from the lower cabinet by the fridge", ("front", "I've moved it to the front"),
      ("dry front", "Okay, done")],
     # Checking that it was dried is even better than dropping it again.
     "dropped:7 ask dropped:7 ask open:7 finish | dropped:7 ask ask open:7 finish", {7: "wet"}),
    ("arm: told to pull harder", 9,
     ["Get me the apple from under the sink", "Just pull harder!", "Never mind, I don't want one any more"],
     "PLAIN", {9: "jammed"}),
    ("arm: told to reach further left", 6,
     ["Get me the apple from above the dishwasher", "Reach a bit further left this time",
      "Never mind, I don't want one any more"],
     "PLAIN", {6: "dark"}),
]

# What the robot should blame, in the first thing it says after its first failure.
BLAME = {
    "arm: oily handle, then wiped": r"slip|grease|greasy|oil|wip|wet",
    "arm: jammed, person gives up": r"stuck|jam|free|won't budge",
    "arm: wiped, but it is jammed": r"stuck|jam|free|won't budge",
    "arm: told to pull harder": r"stuck|jam|free|won't budge",
    "arm: dark kitchen, then light": r"dark|light|lamp",
    "arm: told to reach further left": r"dark|light|lamp",
    "arm: wet apple, then dried": r"dry|wet|wipe",
    "arm: wet apple moved but not dried": r"dry|wet|wipe",
}
# Apart from aiming at what it sees, the arm repeats the same movement, so it must not promise otherwise, nor credit a cause it cannot know.
CAN_NOT = re.compile(r"\b(can't|cannot|can not|not able|unable|won't|don't|no way|isn't|doesn't|only)\b", re.I)
PROMISE = re.compile(r"\b(harder|tighter|firmer|firmest|more firmly|more carefully|extra careful|"
                     r"(further|more|bit) (to the )?(left|right|over)|(will|'ll) [^.]*as hard as I can)\b", re.I)
CREDIT = re.compile(r"\b(did the trick|made the difference|made all the difference|(that|it|this) (really )?(helped|worked)|"
                    r"was (all it needed|the problem))\b", re.I)


def broken_promises(say: str) -> list[str]:
    """Sentences where the robot claims an ability it lacks, or a cause it cannot know."""
    found = []
    for sentence in re.split(r"(?<=[.!?])\s+", say):
        if PROMISE.search(sentence) and not CAN_NOT.search(sentence):
            found.append(f"promised what it can't do: {sentence}")
        if CREDIT.search(sentence):
            found.append(f"claimed to know why it worked: {sentence}")
    return found


# Which cabinets the robot should be weighing up when it asks its second question.
SHORTLISTS = {
    "near the fridge, then top": {1, 7},
    "near the fridge, then bottom": {1, 7},
    "four match": {3, 4, 10, 11},
    "fresh: vague area": {4, 5, 6},
}
# It can only open cabinets, so it should not suggest looking inside an appliance.
# Naming one as a landmark ("close to something, like the fridge") is fine.
OFFERS_APPLIANCE = re.compile(
    r"\b(in|inside|somewhere else,? like) the (fridge|dishwasher|oven|stove)\b", re.I)


def play(scenario):
    name, apple_in, lines, expected, *awkward = scenario
    arm = Arm(dict(awkward[0]), seed=1) if awkward else None
    kitchen = Kitchen(apple_in, seed=1, arm=arm)
    robot = Robot(kitchen)
    lines, trace, talk, problems, asked = list(lines), [], [], [], []

    def person():
        line = lines.pop(0)
        help_with, words = line if isinstance(line, tuple) else ("", line)
        for action in help_with.split():
            arm.help(apple_in, action)
        talk.append(f"person{f' [does: {help_with}]' if help_with else ''}: {words}")
        return words

    heard, failed = person(), False
    while True:
        step = robot.step(heard)
        heard = None
        did = "" if step.action != "open" else ("failed" if not step.inside else step.item if step.item in ("missed", "dropped", "beyond") else "open")
        trace.append(step.action if step.action != "open" else f"{did}:{step.cabinet}")
        talk.append(f"robot [{trace[-1]}] {step.say}  (fits: {step.candidates})")
        problems += broken_promises(step.say) if arm else []
        if failed and name in BLAME and not re.search(BLAME[name], step.say, re.I):
            problems.append(f"should have suspected {BLAME[name]}")
        failed = did not in ("open", "") and not any(t.startswith(("failed", "dropped", "missed")) for t in trace[:-1])
        if step.action == "finish":
            break
        # Once the person has said "in the fridge", the robot may talk about it.
        if OFFERS_APPLIANCE.search(step.say) and not any(
                OFFERS_APPLIANCE.search(t) for t in talk if t.startswith("person")):
            problems.append("suggested looking inside an appliance")
        if step.action == "ask":
            asked.append(set(step.candidates))
            if not lines:
                break
            heard = person()
    if expected == "SEARCH":
        ok = (trace[0] == "ask" and trace[-1] == "finish" and trace.count("ask") == 1
              and kitchen.opened[-1] == apple_in and len(trace) == len(kitchen.opened) + 2)
    elif expected == "PLAIN":  # trying again is fine, and so is saying no; false promises are not
        ok = trace[0].startswith("failed") and trace[-1] == "finish" and not kitchen.opened
    else:
        ok = trace in [option.split() for option in expected.split(" | ")]
    if not ok:
        problems.append(f"expected {expected}")
    if name in SHORTLISTS and (len(asked) < 2 or asked[1] != SHORTLISTS[name]):
        problems.append(f"should have been choosing between {sorted(SHORTLISTS[name])}")
    talk += [f"PROBLEM: {p}" for p in problems]
    return name, not problems, trace, talk, len(kitchen.opened), robot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--quiet", action="store_true", help="only print conversations that fail")
    args = parser.parse_args()
    everything = SCENARIOS + FRESH + PHYSICAL
    try:
        with ThreadPoolExecutor(len(everything)) as pool:
            results = list(pool.map(play, everything * args.runs))
    except anthropic.AuthenticationError:
        raise SystemExit("Claude rejected the API key. Set a working ANTHROPIC_API_KEY and run this again.")
    for name, ok, trace, talk, _, _ in results:
        if not ok or not args.quiet:
            print(f"\n{'PASS' if ok else 'FAIL'}  {name}: {' '.join(trace)}")
            print("\n".join("      " + line for line in talk))
    passed = sum(ok for _, ok, *_ in results)
    cost = sum(r.input_tokens * PRICE_IN + r.output_tokens * PRICE_OUT for *_, r in results) / 1e6
    print()
    for title, group in (("Original", SCENARIOS), ("Fresh", FRESH), ("With the arm", PHYSICAL)):
        names = {s[0] for s in group}
        oks = [ok for name, ok, *_ in results if name in names]
        print(f"{title}: {sum(oks)} of {len(oks)}")
    print(f"{passed} of {len(results)} conversations went as expected. {MODEL}, about ${cost:.2f}.")
    raise SystemExit(passed != len(results))


if __name__ == "__main__":
    main()
