"""Mux the cinematic frames with the twin's own performance audio and karaoke lyrics.

    uv run python -I tracks/blender-pipeline/minilab/make_film.py <anim_dir> <render_dir> <out.mp4>

Lyrics are timed to the notes the simulated arm actually played (`meta.json` notes_on), so a late
or missing note shows up as a late or missing syllable. Jingle Bells (chorus) is public domain.
"""

import json
import subprocess
import sys
from pathlib import Path

anim, render, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
meta = json.loads((anim / "meta.json").read_text())

PHRASES = [
    "Jin gle bells, jin gle bells, jin gle all the way",
    "Oh what fun it is to ride in a one horse o pen sleigh, hey!",
    "Jin gle bells, jin gle bells, jin gle all the way",
    "Oh what fun it is to ride in a one horse o pen sleigh",
]
syll = [p.split(" ") for p in PHRASES]
on = sorted(t for t, _ in meta["notes_on"])
assert sum(map(len, syll)) == len(meta["song_notes"]) == 51, "lyrics do not match the song"


def ts(t):
    t = max(t, 0.0)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


caption = (
    f"Simulated SO-101 twin (MuJoCo), {meta['bpm']:.0f} bpm, joint speed cap "
    f"{meta['max_vel']:g} rad/s - the real arm is tested to 1 rad/s. "
    f"Score {meta['score']['on_time']}/51 notes on time."
)
ass = [
    "[Script Info]",
    "ScriptType: v4.00+",
    "PlayResX: 1920",
    "PlayResY: 1080",
    "",
    "[V4+ Styles]",
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
    "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
    "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
    # karaoke: sung part turns warm gold, unsung stays white
    "Style: Lyric,DejaVu Serif,64,&H0028B4FF,&H00FFFFFF,&H00101010,&H80000000,"
    "0,1,0,0,100,100,1,0,1,3,2,2,60,60,70,1",
    "Style: Cap,DejaVu Sans,26,&H00DDDDDD,&H00DDDDDD,&H00101010,&H80000000,"
    "0,0,0,0,100,100,0,0,1,2,1,7,40,40,30,1",
    "Style: Title,DejaVu Serif,84,&H00FFFFFF,&H00FFFFFF,&H00101010,&H80000000,"
    "0,1,0,0,100,100,2,0,1,3,2,5,60,60,60,1",
    "",
    "[Events]",
    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
]
end_t = len(list((render / "frames").glob("f_*.png"))) / meta["fps"]
ass.append(f"Dialogue: 0,{ts(0)},{ts(on[0] - 0.1)},Title,,0,0,0,,{{\\fad(300,300)}}Jingle Bells")
ass.append(f"Dialogue: 0,{ts(0)},{ts(end_t)},Cap,,0,0,0,,{caption}")
i = 0
for words in syll:
    t0, t_last = on[i], on[i + len(words) - 1]
    nxt = on[i + len(words)] if i + len(words) < len(on) else t_last + 1.2
    karaoke = ""
    for k, w in enumerate(words):
        t = on[i + k]
        t_next = on[i + k + 1] if k + 1 < len(words) else t + 0.45
        karaoke += f"{{\\kf{max(1, round(100 * (t_next - t)))}}}{w} "
    start = t0 - 0.35
    ass.append(
        f"Dialogue: 0,{ts(start)},{ts(nxt - 0.4)},Lyric,,0,0,0,,{{\\fad(150,150)\\k35}}{karaoke}"
    )
    i += len(words)
sub = render / "lyrics.ass"
sub.write_text("\n".join(ass) + "\n")

cmd = [
    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
    "-framerate", str(meta["fps"]), "-i", str(render / "frames" / "f_%04d.png"),
    "-i", str(anim / "performance.wav"),
    "-vf", f"ass={sub}", "-c:v", "libx264", "-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p",
    "-c:a", "aac", "-b:a", "192k", "-shortest", str(out),
]  # fmt: skip
subprocess.run(cmd, check=True)
print(out)
