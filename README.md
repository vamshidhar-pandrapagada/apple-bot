# Which cabinet?

A simulated robot is asked for an apple in a kitchen with 12 closed cabinets. It has to work out which one to open by asking, rather than trying them all.

Needs [uv](https://docs.astral.sh/uv/) and a working Claude API key in `ANTHROPIC_API_KEY`. Each step the robot takes is one paid Claude request.

    uv run server.py               # then open http://127.0.0.1:8712
    uv run evaluate.py             # play 27 scripted conversations and score them
    uv run python -m unittest      # checks that need no API key

- `kitchen.py`: the cabinets, what is visible, and what is hidden
- `brain.py`: the instructions to Claude, which picks ask, open or finish at each step
- `server.py`, `index.html`: the kitchen you can see and talk to

In the page, a simulated arm really pulls the door you name. If the apple is there, it reaches in, picks it up and carries it out; if not, it pushes the door shut again. Use the menu to make the errand awkward and see how the robot copes. When it asks for help, give it some under "Lend a hand" and tell it; each choice does only what it says.

The arm measures how hard it pulled and how much weight it held, and Claude is told those numbers. That is how it can tell a slippery handle (about 5 newtons) from a stuck door (about 50). It is never told the cause.

Still pretend: the base glides on ideal rails instead of wheels, and nobody simulates it carrying the apple across the room to you. The robot is told exactly where the hinge, handle and apple are, because it has no eyes yet. The motion is programmed, not learned, and it only knows how to pick up apples.

- `arm.py`: puts the arm in front of any of the 12 cabinets, and films it
- `door.py`: the door, the apple, the arm, and the pulling and lifting

## Really opening a door and taking out the apple

`door.py` simulates one cabinet and a Franka Panda arm in MuJoCo. Neither the door nor the apple has a motor, so they move only when the gripper pulls or carries them. It needs no API key.

    uv run door.py                      # one attempt, saved as door.gif
    uv run door.py --grip 0.05          # the same, with an oily handle
    uv run door.py --limits             # make the door harder until the arm fails
    uv run python -m unittest test_door # checks that nothing is faked

The arm model in `panda/` is from Google DeepMind's MuJoCo Menagerie (Apache 2.0, see `panda/LICENSE`). `door.py` changes its gripper force and fingertip shape when loading it.
