"""`uv run minilab-sim`: key press (`minilab_press`), fader/encoder (`minilab_cc`) and songs
(`minilab_melody`)."""

from robot_manipulator.sim import minilab_cc, minilab_melody  # noqa: F401  (register commands)
from robot_manipulator.sim.minilab_press import app

if __name__ == "__main__":
    app()
