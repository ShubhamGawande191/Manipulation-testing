"""`uv run minilab-sim`: key press (`minilab_press`), fader/encoder (`minilab_cc`) and songs
(`minilab_melody`)."""

from robot_manipulator.sim import (  # noqa: F401  (register commands)
    minilab_anim,
    minilab_audit,
    minilab_cc,
    minilab_force,
    minilab_melody,
    minilab_remix,
    minilab_video,
)
from robot_manipulator.sim.minilab_press import app

if __name__ == "__main__":
    app()
