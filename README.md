# Which cabinet?

A simulated robot is asked for an apple in a kitchen with 12 closed cabinets. It has to work out which one to open by asking, rather than trying them all.

Needs [uv](https://docs.astral.sh/uv/) and a working Claude API key in `ANTHROPIC_API_KEY`. Each step the robot takes is one paid Claude request.

    uv run server.py               # then open http://127.0.0.1:8712
    uv run evaluate.py             # play 34 scripted conversations and score them
    uv run evaluate.py --photos 40 # only test telling apples from tomatoes, on random shelves
    uv run evaluate.py --arm       # only the conversations that use the arm and camera
    uv run python -m unittest      # checks that need no API key

- `kitchen.py`: the cabinets, what is visible, and what is hidden
- `brain.py`: the instructions to Claude, which picks ask, open or finish at each step
- `server.py`, `index.html`: the kitchen you can see and talk to

In the page, a simulated arm really pulls the door you name. If the apple is there, it reaches in, picks it up and carries it out; if not, it pushes the door shut again. Use the menu to make the errand awkward and see how the robot copes. When it asks for help, give it some under "Lend a hand" and tell it; each choice does only what it says.

The arm measures how hard it pulled and how much weight it held, and Claude is told those numbers. That is how it can tell a slippery handle (about 5 newtons) from a stuck door (about 50). It is never told the cause.

The robot has one simulated camera, on a mast that moves with its base. It gives a colour picture and distances, with blur, speckle and small mounting errors added. From that the robot works out how far open the door is, where the handle is, and where anything small enough to pick up is standing on the shelf. To find out what those things are, it sends Claude one close-up photo with a numbered box round each, and Claude answers with their names and which one to take. Claude is given the photo and the name of the item, nothing else. If Claude says it can't tell, for example because an apple's stalk points straight at the camera, the robot lets go of the door, turns its arm out of the way, and moves to where it can see the same things from a different side. It takes up to three photos before it makes up its mind. Each look at something on a shelf is one more paid request. The apple is put somewhere new each time. The page shows each picture with a box round what it found. Closing its fingers then corrects the last few millimetres.

Still pretend: the base glides on ideal rails instead of wheels, it can also rise by 60 cm for a view from above, the camera's head turns instantly and perfectly, and nobody simulates it carrying the apple across the room to you. The robot knows the plan of the kitchen, the size of the doors and exactly where it is parked. It finds doors and handles by simple rules (blue is a door, a pale upright bar is a handle), so a kitchen in other colours would defeat it. The apple and tomato are drawn to look real but are simple shapes underneath, and the tomato always stands with its green star up. When a cabinet holds something too big for its hand, the program tells it what. The motion is programmed, not learned, and it only knows how to pick up apples.

- `arm.py`: puts the arm in front of any of the 12 cabinets, and films it
- `eyes.py`: the camera, and finding the door, handle and apple in its picture
- `fruit.py`: what the apple and tomato look like
- `sizes.py`: the sizes the robot knows in advance
- `door.py`: the door, the apple, the arm, and the pulling and lifting

## Really opening a door and taking out the apple

`door.py` simulates one cabinet and a Franka Panda arm in MuJoCo. Neither the door nor the apple has a motor, so they move only when the gripper pulls or carries them. It needs no API key.

    uv run door.py                      # one attempt, saved as door.gif
    uv run door.py --grip 0.05          # the same, with an oily handle
    uv run door.py --limits             # make the door harder until the arm fails
    uv run door.py --light 0.03         # the same, in the dark
    uv run python -m unittest test_door test_eyes # checks that nothing is faked

The arm model in `panda/` is from Google DeepMind's MuJoCo Menagerie (Apache 2.0, see `panda/LICENSE`). `door.py` changes its gripper force and fingertip shape when loading it.

## The video

`video/apple-bot.mp4` replays recorded test runs, sped up and trimmed, on a redrawn version of the page. `video/post.md` is the text that goes with it. `video/make.sh` films the runs again and rebuilds the video; it is free, because it uses Claude's saved answers. The recorded words are in `video/draw.py`.
