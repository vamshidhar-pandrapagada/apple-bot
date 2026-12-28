As this year ends and a new one begins, I've set out to learn something new. AI never stops changing, and the part that interests me most right now is physical AI.

So I put together a small learning project: a simulated robot arm that fetches an apple from a kitchen. It's nothing groundbreaking, but it's my first step.

Let's take a scenario. I ask the robot for an apple, but the cabinet handle is slippery (level 2 in the video). Who actually figures that out?

1. I make the handle slippery, but I don't tell the robot.
2. The arm pulls and its fingers slip off. That's simulated physics, not a script.
3. The AI is told that it slipped, and how hard the arm was pulling.
4. It follows a simple rule: if it slips after a light pull, the handle is slippery, not stuck. So it asks me to wipe it.
5. I wipe it, and the arm tries again.

The AI never moves the arm. It only decides what to do and what to ask me. The movements are programmed, not learned.

I directed and tested this, and Claude Code wrote the code. The video shows real test runs, trimmed and sped up, on a redrawn app screen.

Next, I want to train a robot instead of programming it, maybe starting with NVIDIA's Microduck tutorial. After that, I'd love to try a small real arm.

If you work with robots, which one would you start with?

Built with MuJoCo, its Franka Panda arm model, and Claude.
Code and diagram: https://github.com/vamshidhar-pandrapagada/apple-bot

#PhysicalAI #Robotics #LearningInPublic
