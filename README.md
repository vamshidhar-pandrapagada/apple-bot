# Apple-bot

Ask a simulated kitchen robot for an apple. It works out which of 12 closed cabinets to open, pulls the door, finds the apple and picks it up. When something goes wrong, it works out what probably happened and asks you for the right help.

![The robot's fingers slid off a slippery handle, and it asks the person to wipe it](docs/slippery-handle.jpg)

https://github.com/user-attachments/assets/3cb4e6f1-b12c-42e2-812b-094a798d05c0

The video is 1:56 long, with no sound: seven levels, from an easy errand to telling an apple from a tomato. There is also a [sharper copy to download](https://github.com/vamshidhar-pandrapagada/apple-bot/raw/main/video/apple-bot.mp4) (26 MB).

I built this to start learning about physical AI. I directed and tested it, and Claude Code wrote the code. Everything happens in a simulation: there is no real robot, and the arm's movements are programmed, not learned.

**Contents:** [The idea](#the-idea) · [Who does what](#who-does-what) · [One errand, start to finish](#one-errand-start-to-finish) · [What gets handed over](#what-gets-handed-over) · [How it works out what went wrong](#how-it-works-out-what-went-wrong) · [How it sees](#how-it-sees) · [Try it](#try-it) · [How well it works](#how-well-it-works) · [What is real and what is pretend](#what-is-real-and-what-is-pretend) · [The files](#the-files) · [Credits](#credits) · [Licence](#licence)

## The idea

**Claude never moves the arm. It decides what to do and what to ask.**

An ordinary program moves the arm, and a physics engine decides what happens when the fingers touch something. So the door can really slip out of the robot's grip, and nobody has told Claude why.

## Who does what

| | Its job | What it can't do |
|---|---|---|
| **You** | Ask for the apple, answer questions, and lend a hand: wipe the handle, turn on the light, dry the apple | Move the arm |
| **Claude** (the mind) | Understands what you say, chooses to ask, open a cabinet or finish, works out what probably went wrong, and names what is in the robot's photo | Move the arm, pull harder, or see where the apple is hidden |
| **The program** (the nerves) | Finds the door and handle in the camera picture, plans and runs every movement, measures forces, notices a slip, and reports back in plain words | Understand language, or tell an apple from a tomato |
| **Physics** (the world) | The MuJoCo engine works out friction, weight and contact, 500 times per simulated second | Know what anyone wanted to happen |

## One errand, start to finish

Here the handle is oily, and the robot has not been told. Read from top to bottom: each arrow that crosses into another column is a handover.

![Swim lane diagram with four columns: you, Claude, the program and physics. The 18 steps are listed in the table below.](docs/who-does-what.svg)

| Step | Who | What happens | Handed over to the next |
|---|---|---|---|
| 1 | You | Ask for an apple | Your words |
| 2 | Claude | All 12 cabinets still fit, so it asks instead of guessing | A question |
| 3 | You | Answer: "The upper one by the fridge" | Your words |
| 4 | Claude | Only cabinet 1 fits now, so it chooses to open it | A decision: `open`, cabinet 1 |
| 5 | Program | Takes a picture, finds the handle, moves the hand there, grips and pulls | Forces on the simulated motors |
| 6 | Physics | The oily handle has too little friction, so the fingers slide off | Where everything now is, and the contact forces |
| 7 | Program | Notices the gripper has closed on nothing and stops pulling | A report in words, with how hard it had pulled |
| 8 | Claude | It slipped after a light pull, so the handle is probably slippery | A request for help |
| 9 | You | Wipe the handle, then say so. Claude can't tell that you did it until you say | Your words |
| 10 | Claude | Chooses to open the same cabinet again | A decision: `open`, cabinet 1 |
| 11 | Program | Finds the handle again and pulls in exactly the same way | Forces on the motors |
| 12 | Physics | This time the grip holds, and the door swings open | Where everything now is |
| 13 | Program | Photographs the shelf and puts a numbered box round each object | One photo |
| 14 | Claude | Says what each object is and which one is the apple | Names and a number |
| 15 | Program | Works out where that object is from the camera's distance readings, reaches in, grips and lifts | Forces on the motors |
| 16 | Physics | Friction alone holds the apple. Nothing is glued to the hand | Where everything now is |
| 17 | Program | Checks the fingers are still holding something | A report: "You reached in, picked it up…" |
| 18 | Claude | Hands it over: "Here's your apple" | |

Steps 13 to 15 can repeat. If Claude can't tell what something is, the robot moves and takes another photo from a different side, up to three in all.

## What gets handed over

There are only four kinds of message between Claude and the rest.

**1. Your words, to Claude.** They are passed on as you typed them.

**2. Claude's decision, to the program.** Claude has to answer in a fixed form, so the program never has to guess what it meant. For example:

```json
{
  "looking_for": "apple",
  "why": "Only one upper cabinet is next to the fridge.",
  "candidates": [1],
  "action": "open",
  "cabinet": 1,
  "say": "Got it, I'll open the upper cabinet right next to the fridge."
}
```

`action` is always `ask`, `open` or `finish`. There is no way for Claude to say how to move.

**3. The program's report, to Claude.** After the slip in step 7, this is all Claude is told about it:

> You tried to open cabinet 1. You gripped the handle and pulled, but it slid out of your fingers. The hardest you pulled before it slid was about 5 newtons. The door is still shut and you have not seen inside.

**4. The photo, to Claude, and its answer.** This is a separate request. Apart from its instructions, it holds only the photo and the name of the item, not the conversation. Claude answers with a name for each numbered box, which one to pick (or none), and whether another angle would help.

### What Claude is never told

- Where the apple is hidden
- That you made the handle oily, jammed the door or turned off the light
- That you helped, unless you say so
- What the robot is really holding, if it picked up the wrong thing

## How it works out what went wrong

Slipping has more than one cause. An oily handle and a jammed door both end with the fingers sliding off, but not after the same pull:

| What is wrong | What the program measures | What Claude should ask for |
|---|---|---|
| Nothing | The door opens with a pull of about 9 newtons | |
| Oily handle | The fingers slide off at about 5 newtons | Wipe the handle |
| Jammed door | The fingers slide off at about 50 newtons | Free the door |
| Dark kitchen | The picture is almost black, so it never touches the door | Turn on the light |
| Wet apple | It slides out after the fingers carried about 1 newton; an ordinary apple weighs about 1.5 | Dry the apple |

To be fair about how clever this is: Claude's instructions explain that a slip after a light pull means slippery and a slip near 50 newtons means stuck. Claude applies that to what happened and puts it into everyday words. It did not discover the rule.

The robot also can't try harder. It moves the same way every time, so only a change in the kitchen can help, and its instructions tell it to say so.

## How it sees

![The robot's camera view, with boxes round an apple and a tomato](docs/robot-camera.jpg)

The robot has one simulated camera on a mast, which gives a colour picture and the distance to every point in it. The picture has blur, speckle and small mounting errors added, because real cameras aren't perfect.

1. **The program finds things.** Blue is a door, a pale upright bar is a handle, and anything of a grabbable size that stands clear of the shelf gets a numbered box. It does not know what the things are.
2. **Claude recognises them.** It names each numbered thing and picks the apple, or says it can't tell.
3. **The program aims the hand.** The distance readings say where the chosen thing is.

So Claude says *which one*, and the camera's distances say *where*.

## Try it

You need [uv](https://docs.astral.sh/uv/), which installs everything else. I have only run it on a Mac.

**Free, no Claude account needed**

```bash
uv run door.py               # one attempt at the door and apple, saved as door.gif
uv run door.py --grip 0.05   # the same with an oily handle
uv run door.py --light 0.03  # the same in the dark
uv run door.py --limits      # make each thing harder until the arm fails
uv run lab/grip.py           # a page where you guess whether it will drop the apple
uv run python -m unittest    # 46 checks, about two minutes
```

Open the grip lab at http://127.0.0.1:8714 once it says it is ready.

**The full robot, which uses Claude and costs money**

```bash
ant auth login               # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
uv run server.py             # then open http://127.0.0.1:8712
```

Every step the robot takes is one paid request, and so is every look at a shelf with something on it.

In the page, click a cabinet to hide the apple there and say "Get me an apple". Then use **Make it awkward** to cause trouble: an oily handle, a jammed door, a handle that isn't where the plan says, a dark kitchen, a wet apple, a tomato beside the apple, or a tomato instead of it. When the robot asks for help, choose something under **Lend a hand** and tell it. Each choice does only what it says, so the wrong help changes nothing.

**You against Claude: who predicts the physics better?**

```bash
uv run lab/predict.py                # the quiz: 12 apples, will the robot carry or drop each one? Free
uv run lab/predict.py --show         # exactly what Claude is told. Free, but it lists the questions
uv run lab/predict.py --ask-claude   # collects Claude's guesses. Paid: 6 requests, which cost me about $0.17
```

Open the quiz at http://127.0.0.1:8715 and lock in your guesses. Once Claude has answered too, the simulator runs each question and marks you both. Claude takes it two ways: with the settings alone, and with the runs in your grip lab notebook as well. So play with the grip lab first, or the second Claude has nothing extra to go on.

The robot's server only listens on your own computer. It has no login, so don't put it on the internet: anyone who reached it could spend your Claude credit.

## How well it works

The last full test of this version used Claude Opus 5.6 in December 2026 and cost $1.78:

| Test | Result |
|---|---|
| Pick the apple from a shelf that also has a tomato | 40 of 40 |
| Full conversations using the arm and camera, including things going wrong | 19 of 19 |

These are small tests in one simulated kitchen. The 40 shelves are the same every time, and I had already fixed problems that earlier runs found, so read this as "it does what it was built to do", not as proof that it would work elsewhere.

```bash
uv run evaluate.py --photos 40   # the shelves (paid)
uv run evaluate.py --arm         # the conversations that use the arm (paid)
uv run evaluate.py               # all 34 scripted conversations (paid)
```

## What is real and what is pretend

**Really simulated**

- The door and the apple have no motors. They move only when something pushes, pulls or carries them.
- Grip is friction. If the fingers can't hold the weight, the apple falls.
- The robot finds the handle and the apple from its camera picture, not from the simulator's own records.
- The apple is put somewhere new on the shelf each time.

**Pretend, or made easier**

- The base glides on perfect rails, can rise by 60 cm, and nobody simulates it crossing the room to you.
- The robot knows the plan of the kitchen, the size of the doors and exactly where it is parked.
- It finds doors by their blue paint, so a kitchen in other colours would defeat it.
- There is one style of apple, and the tomato always stands with its green star up.
- The apple is a hard ball that can't bruise, however hard the fingers squeeze.
- It can only pick up apples. If a cabinet holds something else, such as plates, the program tells Claude what is inside.

**Would it work on a real arm?** Not as it is. The way the jobs are split would carry over, but the movements are worked out for a Franka Panda. A small hobby arm has a different shape, less reach and less strength, and real cameras have to cope with glare and shadows.

## The files

| File | What it does |
|---|---|
| `brain.py` | The instructions to Claude, the form it answers in, and the photo request |
| `kitchen.py` | The 12 cabinets: what can be seen, and what is hidden |
| `arm.py` | Puts the arm in front of a cabinet, causes the troubles, applies your help, and writes the reports for Claude |
| `door.py` | The physics scene, and all the reaching, gripping, pulling and lifting |
| `eyes.py` | The camera, and finding the door, handle and objects in its picture |
| `fruit.py`, `sizes.py` | What the fruit looks like, and the sizes the robot knows in advance |
| `server.py`, `index.html` | The page you talk to |
| `evaluate.py` | The paid tests |
| `test_door.py`, `test_eyes.py`, `test_offline.py` | The free checks |
| `lab/` | Two small experiments: a grip lab, and a quiz where you and Claude predict what the robot will do |
| `video/` | The finished video and the scripts that make it (Mac only). It replays recorded test runs, sped up and trimmed, on a redrawn version of the page |
| `docs/` | The pictures in this README |
| `panda/` | The arm model |

## Credits

- **Vamshidhar Pandrapagada**: the idea, the direction and the testing. That includes having the robot ask before it opens anything, the slippery handles and jammed doors, and the tomato beside the apple.
- **[MuJoCo](https://mujoco.org)**, the physics engine, from Google DeepMind.
- **The Franka Panda arm model** in `panda/`, from Google DeepMind's [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), under the Apache 2.0 licence (see `panda/LICENSE`). `door.py` changes its gripper force and fingertip shape when loading it. The real arm is made by Franka.
- **[Claude](https://claude.com)**, from Anthropic: the robot's mind and, as Claude Code, the writer of the program.

## Licence

The code in this repository is under the [MIT licence](LICENSE): you may use, change and share it, as long as you keep the copyright notice.

The arm model in `panda/` comes from Google DeepMind's MuJoCo Menagerie and stays under its own [Apache 2.0 licence](panda/LICENSE).
