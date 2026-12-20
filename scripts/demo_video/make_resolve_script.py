"""Turn the clips from record.py into a DaVinci Resolve script (works in the free edition).

    python scripts/demo_video/make_resolve_script.py

Renders the captions as ProRes 4444 clips with alpha and installs "LTN Demo Build" in
Resolve's Workspace > Scripts menu. Running it there creates a new project with one
timeline per platform and renders them to outputs/demo_video/renders/.
"""
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "demo_video"
MENU = Path(os.environ["APPDATA"]) / "Blackmagic Design/DaVinci Resolve/Support/Fusion/Scripts/Utility"
ALL = ["title", "roles", "membership", "llm", "predict", "about", "end"]
# timeline name -> (layout, scenes, bitrate in kb/s)
TIMELINES = {
    "youtube_1920x1080": ("landscape", ALL, 16000),
    "x_1920x1080": ("landscape", ["title", "roles", "llm", "about", "end"], 12000),
    "linkedin_1080x1350": ("portrait", ALL, 12000),
    "github_gif_source": ("landscape", ["roles"], 16000),
}


def frames(clip: Path) -> int:
    out = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v", "-show_entries",
                          "stream=nb_read_packets", "-of", "csv=p=0", str(clip)], check=True, capture_output=True, text=True)
    return int(out.stdout.strip().strip(","))


def lua(v) -> str:
    if isinstance(v, dict):
        return "{" + ",".join(f"[{lua(k)}]={lua(x)}" for k, x in v.items()) + "}"
    if isinstance(v, list):
        return "{" + ",".join(map(lua, v)) + "}"
    return json.dumps(v, ensure_ascii=False)


def load(layout: str) -> dict:
    d = OUT / layout
    edl = json.loads((d / "edl.json").read_text(encoding="utf-8"))
    fps, scenes = edl["fps"], {}
    for s in edl["scenes"]:
        n = min(frames(d / s["clip"]), round(s["duration"] * fps))
        caps = []
        for c in s["cues"]:
            a, b = round(c["t"] * fps), min(round(c["end"] * fps), n)
            mov = (d / c["png"]).with_suffix(".mov")
            if not mov.exists() or mov.stat().st_mtime < (d / c["png"]).stat().st_mtime or frames(mov) != b - a:
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-framerate", str(fps), "-i", str(d / c["png"]),
                            "-frames:v", str(b - a), "-vf", "format=rgba,fade=in:0:6:alpha=1", "-threads", "2", "-c:v", "prores_ks",
                            "-profile:v", "4444", "-pix_fmt", "yuva444p10le", str(mov)], check=True)
            caps.append({"path": mov.as_posix(), "at": a, "frames": b - a})
        scenes[s["name"]] = {"path": (d / s["clip"]).as_posix(), "frames": n, "captions": caps}
    return {"w": edl["width"], "h": edl["height"], "fps": fps, "scenes": scenes}


def main():
    layouts = {k: load(k) for k in ("landscape", "portrait")}
    spec = []
    for name, (layout, names, kbps) in TIMELINES.items():
        L = layouts[layout]
        spec.append({"name": name, "w": L["w"], "h": L["h"], "fps": L["fps"], "kbps": kbps,
                     "scenes": [L["scenes"][n] for n in names]})
    renders = OUT / "renders"
    renders.mkdir(exist_ok=True)
    head = (f"local SPEC = {lua(spec)}\nlocal RENDERS = {lua(renders.as_posix())}\n"
            f"local LOG = {lua((OUT / 'resolve_log.txt').as_posix())}\n")
    body = (Path(__file__).with_name("resolve_build.lua")).read_text(encoding="utf-8")
    MENU.mkdir(parents=True, exist_ok=True)
    target = MENU / "LTN Demo Build.lua"
    target.write_text(head + body, encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
