I've recently become really interested in physical AI, and I'm actively learning about it. So I tried a small starter project: a simulated robot arm that fetches an apple from a kitchen.

You ask for an apple. If it isn't clear which of the 12 cabinets to open, the robot asks. Then it opens the door, looks inside and picks the apple up.

The fun part was making its life difficult:

🚪 Slippery handles and jammed doors
💧 A wet apple that slides out of its grip
🌑 A dark kitchen
🍅 A tomato sitting right next to the apple

The tomato taught me the most. In one test, the apple's stalk was hidden, and the AI could only label it "something unclear". So the robot moved, looked again from another angle, and picked the right one. You can see this in level 7 of the video.

To be clear, this is all simulation, and the arm's movements are programmed, not learned. The video replays real test runs, sped up and trimmed, on a redrawn version of the app's screen. I directed and tested it, and Claude Code wrote the code.

It's only a start, but this space is incredibly interesting. Next, I want to explore how this plays out in the real world, where dexterity gets really hard. More to come!

If you work in robotics or physical AI, what should I learn or try next?

Built with MuJoCo and the Franka Panda arm model from MuJoCo Menagerie (Google DeepMind), and Claude (Anthropic).

#PhysicalAI #Robotics #LearningInPublic
