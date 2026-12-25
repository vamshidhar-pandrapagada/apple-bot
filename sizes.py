"""Sizes the robot knows in advance, in metres: every door in this kitchen is the same make."""
WIDTH, HEIGHT, THICK = 0.40, 0.60, 0.018      # door
HANDLE_R, HANDLE_OUT = 0.006, 0.045           # bar radius, gap from door to bar
RADIUS = WIDTH - 0.04                         # hinge to handle, where handles are meant to be
APPLE_R = 0.033                               # a smallish apple; the gripper opens 8 cm at most
