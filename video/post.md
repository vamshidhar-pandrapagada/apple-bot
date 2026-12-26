I've recently become really interested in physical AI, so I tried a small starter project: a simulated robot arm that fetches an apple from a kitchen.

Here's what happens behind the scenes when a handle is slippery (level 2 in the video):

1️⃣ I make the handle slippery. The robot isn't told.
2️⃣ The arm pulls and slips. That's simulated physics, not a script.
3️⃣ The AI is told it slipped, and how hard the arm pulled.
4️⃣ It applies a simple rule: slipping after a light pull means a slippery handle, not a stuck door. So it asks me to wipe it.
5️⃣ I wipe it, and the arm tries again.

The AI never moves the arm. It decides what to do and what to ask.

Jammed doors, a wet apple and a dark kitchen work much the same way. If it can't tell apple from tomato, it looks again from another angle.

The arm's movements are programmed, not learned. The video shows real test runs, trimmed and sped up, on a redrawn app screen. I directed and tested it; Claude Code wrote the code.

Next, I want to work on dexterity, where it gets really hard, by programming a small toy robot. Which one would you start with?

I built this with MuJoCo, Google DeepMind's free physics simulator for robots, and its model of the Franka Panda, a real research arm. The AI is Claude, from Anthropic.

#PhysicalAI #Robotics #LearningInPublic
