I've recently become really interested in physical AI, so I tried a small starter project: a simulated robot arm that fetches an apple from a kitchen.

Here's what happens behind the scenes when a door handle is slippery (level 2 in the video):

1️⃣ I make the handle slippery. The robot isn't told.
2️⃣ The arm pulls and its fingers slide off. That's simulated physics, not a script.
3️⃣ The AI is told that it slipped, and how hard the arm had pulled.
4️⃣ It applies a simple rule: a slip after a light pull means a slippery handle, after a hard pull a stuck door. So it asks me to wipe the handle.
5️⃣ I wipe it, and the arm tries again.

The AI never moves the arm. It decides what to do and what to ask.

Jammed doors, a wet apple and a dark kitchen work much the same way. And if it can't tell an apple from a tomato, it looks again from another angle.

It's all simulation, and the arm's movements are programmed, not learned. The video shows real test runs, sped up and trimmed, on a redrawn app screen. I directed and tested it; Claude Code wrote the code.

Next: the real world, where dexterity gets really hard. If you work in robotics, what should I learn next?

Built with MuJoCo, its Franka Panda arm model (Google DeepMind) and Claude (Anthropic).

#PhysicalAI #Robotics #LearningInPublic
