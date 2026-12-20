"""Record the static demo as scene clips, title/end cards and caption overlays.

Writes outputs/demo_video/<layout>/ with one MP4 per scene, one PNG per caption and
edl.json (scene order, caption cues), which make_resolve_script.py turns into timelines.

    python scripts/export_static_demo.py        # demo/static_build/ must exist
    python scripts/demo_video/record.py [landscape|portrait ...]

Frames come from the Chrome DevTools screencast (lossless PNG, only when the page
changes) and are retimed to 30 fps with ffmpeg, so text stays sharp.
"""
from __future__ import annotations

import base64
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "demo" / "static_build"
OUT = ROOT / "outputs" / "demo_video"
FPS = 30
BAND_BG = "#14161b"
SPACE_URL = "huggingface.co/spaces/NicolaDiSalvatore/ltn-grounded-axioms"
CODE_URL = "github.com/NicolaDiSalvatore/ltn-grounded-axioms"

# Layout size (CSS px) x zoom = recorded size; the band below it holds the captions.
LAYOUTS = {
    "landscape": dict(vw=1280, vh=640, dsf=1.5, W=1920, H=1080, font=40),
    "portrait": dict(vw=960, vh=1080, dsf=1.125, W=1080, H=1350, font=40),
}
CONTENT_TYPES = {".js": "text/javascript", ".css": "text/css", ".html": "text/html", ".json": "application/json",
                 ".png": "image/png"}

CURSOR_JS = r"""
(() => {
  const init = () => {
    if (document.getElementById('__cur')) return;
    document.body.style.zoom = String(window.__ZOOM || 1);
    const Z = window.__ZOOM || 1, tipCss = document.createElement('style');
    tipCss.textContent = `#tip { zoom: ${1 / Z}; font-size: ${15 * Z}px !important; max-width: ${380 * Z}px !important; padding: ${10 * Z}px ${14 * Z}px !important; }`;
    document.head.appendChild(tipCss);
    const c = document.createElement('div');
    c.id = '__cur';
    c.innerHTML = '<svg width="38" height="38" viewBox="0 0 24 24"><path d="M4 2l15 11.5-6.6.9 3.9 7.3-2.7 1.4-3.9-7.4L4 20z" fill="#111" stroke="#fff" stroke-width="1.6" stroke-linejoin="round"/></svg>';
    Object.assign(c.style, {position: 'fixed', left: '0', top: '0', zIndex: 2147483647, pointerEvents: 'none',
      transform: 'translate(-100px,-100px)', filter: 'drop-shadow(0 1px 2px rgba(0,0,0,.35))'});
    document.documentElement.appendChild(c);
    document.addEventListener('mousemove', (e) => { c.style.transform = `translate(${e.clientX - 5}px, ${e.clientY - 3}px)`; }, true);
    document.addEventListener('mousedown', (e) => {
      const r = document.createElement('div');
      Object.assign(r.style, {position: 'fixed', left: `${e.clientX - 26}px`, top: `${e.clientY - 26}px`, width: '52px', height: '52px',
        borderRadius: '50%', background: 'rgba(59,91,219,.35)', zIndex: 2147483646, pointerEvents: 'none',
        transition: 'transform .45s ease-out, opacity .45s ease-out'});
      document.documentElement.appendChild(r);
      requestAnimationFrame(() => { r.style.transform = 'scale(1.8)'; r.style.opacity = '0'; });
      setTimeout(() => r.remove(), 600);
    }, true);
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
"""


def serve(route):
    rel = route.request.url.split("demo.local/", 1)[1].split("?")[0].split("#")[0] or "index.html"
    f = SITE / rel
    if f.is_file():
        route.fulfill(status=200, body=f.read_bytes(), headers={"content-type": CONTENT_TYPES.get(f.suffix, "application/octet-stream")})
    else:
        route.fulfill(status=404, body="")


class Recorder:
    """Screencast one scene at a time; cues are seconds from the scene start."""

    def __init__(self, page: Page, layout: dict, outdir: Path):
        self.page, self.L, self.outdir = page, layout, outdir
        self.cdp = page.context.new_cdp_session(page)
        self.cdp.on("Page.screencastFrame", self._frame)
        self.frames: list[tuple[float, bytes]] = []
        self.scenes: list[dict] = []
        self.mouse = (layout["vw"] * layout["dsf"] / 2, layout["vh"] * layout["dsf"] / 2)

    def _frame(self, ev):
        self.frames.append((time.time(), base64.b64decode(ev["data"])))
        self.cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})

    def start(self, name: str, band: bool = True):
        self.frames, self.cues, self.name, self.band = [], [], name, band
        self.t0 = time.time()
        w, h = round(self.L["vw"] * self.L["dsf"]), round(self.L["vh"] * self.L["dsf"])
        self.cdp.send("Page.startScreencast", {"format": "png", "maxWidth": w, "maxHeight": h, "everyNthFrame": 1})
        self.wait(0.15)

    def cue(self, text: str):
        self.cues.append({"t": round(time.time() - self.t0, 3), "text": text})

    def wait(self, s: float):
        self.page.wait_for_timeout(int(s * 1000))

    def stop(self):
        end = time.time()
        self.cdp.send("Page.stopScreencast")
        clip = self.outdir / f"{len(self.scenes):02d}_{self.name}.mp4"
        encode(self.frames, self.t0, end, clip, self.L if self.band else None)
        dur = round(end - self.t0, 3)
        for i, c in enumerate(self.cues):
            c["end"] = self.cues[i + 1]["t"] if i + 1 < len(self.cues) else dur
        self.scenes.append({"name": self.name, "clip": clip.name, "duration": dur, "cues": self.cues})
        print(f"  {clip.name}: {dur:.1f}s, {len(self.frames)} frames")

    # ── interactions ────────────────────────────────────────────────────
    def move(self, sel: str, dur: float = 0.6, fx: float = 0.5):
        box = self.page.locator(sel).first.bounding_box()
        x, y = box["x"] + box["width"] * fx, box["y"] + box["height"] / 2
        x0, y0 = self.mouse
        n = max(8, int(dur * 60))
        for i in range(1, n + 1):
            t = i / n
            e = t * t * (3 - 2 * t)
            self.page.mouse.move(x0 + (x - x0) * e, y0 + (y - y0) * e)
            self.page.wait_for_timeout(int(dur * 1000 / n))
        self.mouse = (x, y)

    def click(self, sel: str, dur: float = 0.6):
        self.move(sel, dur)
        self.wait(0.12)
        self.page.mouse.down()
        self.wait(0.08)
        self.page.mouse.up()
        self.wait(0.15)

    def type_into(self, sel: str, text: str):
        self.click(sel)
        self.page.keyboard.type(text, delay=85)

    def scroll_to(self, sel: str, block: str = "start", settle: float = 0.9):
        self.page.evaluate(
            "([s, b]) => document.querySelector(s).scrollIntoView({behavior: 'smooth', block: b})", [sel, block])
        self.wait(settle)
        self.mouse_refresh()

    def mouse_refresh(self):
        # keep the drawn cursor where the real one is after the page scrolls
        self.page.mouse.move(*self.mouse)


def encode(frames, t0, end, clip: Path, layout: dict | None):
    tmp = Path(tempfile.mkdtemp(prefix="frames_"))
    try:
        lines = []
        for i, (ts, png) in enumerate(frames):
            (tmp / f"{i:05d}.png").write_bytes(png)
            nxt = frames[i + 1][0] if i + 1 < len(frames) else end
            start = t0 if i == 0 else ts  # stretch the first frame back to the scene start
            lines += [f"file '{i:05d}.png'", f"duration {max(nxt - start, 0.001):.4f}"]
        lines.append(f"file '{len(frames) - 1:05d}.png'")
        (tmp / "list.txt").write_text("\n".join(lines))
        vf = f"fps={FPS}"
        if layout:
            vf += f",pad={layout['W']}:{layout['H']}:0:0:color={BAND_BG}"
        vf += ",format=yuv420p"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"),
                        "-vf", vf, "-t", f"{end - t0:.3f}", "-r", str(FPS), "-c:v", "libx264", "-preset", "slow", "-crf", "12",
                        "-movflags", "+faststart", str(clip)], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def card_html(kind: str, L: dict) -> str:
    big = 64 if L["W"] > L["H"] else 58
    if kind == "title":
        body = f"""
          <p class="kicker a1">MSc thesis · Politecnico di Torino</p>
          <h1 class="a2" style="font-size:{big}px">Can logical rules teach a network <span>who does what?</span></h1>
          <p class="sub a3">Logic Tensor Networks trained on axioms built from Visual Genome, ConceptNet and WordNet,
            next to the same networks trained on facts only.</p>
          <p class="by a4">Nicola Di Salvatore</p>"""
    else:
        body = f"""
          <h1 class="a1" style="font-size:{big}px">Try it in your browser</h1>
          <p class="sub a2">Four models, about 12 MB, no install.</p>
          <p class="url a3"><b>Demo</b> {SPACE_URL}</p>
          <p class="url a4"><b>Code</b> {CODE_URL}</p>"""
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
      html,body{{margin:0;height:100%;background:#f7f7f5;color:#1c1d21;font-family:"Segoe UI",system-ui,sans-serif}}
      .c{{height:100%;display:flex;flex-direction:column;justify-content:center;padding:0 {'110px' if L['W'] > L['H'] else '64px'};
         background:radial-gradient(1200px 600px at 85% 10%,#e7ecfd 0,rgba(231,236,253,0) 70%)}}
      h1{{margin:0 0 22px;line-height:1.12;letter-spacing:-.02em;font-weight:700;max-width:16em}}
      h1 span{{color:#3b5bdb}}
      .kicker{{margin:0 0 18px;font-size:22px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:#3b5bdb}}
      .sub{{margin:0 0 30px;font-size:27px;line-height:1.45;color:#5d6270;max-width:34em}}
      .by{{margin:0;font-size:24px;font-weight:600}}
      .url{{margin:0 0 14px;font-size:{27 if L['W'] > L['H'] else 23}px;font-family:"Cascadia Code",Consolas,monospace;color:#1c1d21;overflow-wrap:anywhere}}
      .url b{{display:{'inline-block' if L['W'] > L['H'] else 'block'};min-width:3.6em;font-family:"Segoe UI",system-ui,sans-serif;color:#3b5bdb}}
      .a1,.a2,.a3,.a4{{opacity:0;transform:translateY(14px);animation:up .7s cubic-bezier(.2,.7,.2,1) forwards}}
      .a2{{animation-delay:.25s}}.a3{{animation-delay:.5s}}.a4{{animation-delay:.75s}}
      @keyframes up{{to{{opacity:1;transform:none}}}}
    </style></head><body style="zoom:{L['dsf']}"><div class="c">{body}</div></body></html>"""


def caption_html(text: str, L: dict) -> str:
    band = L["H"] - round(L["vh"] * L["dsf"])
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
      html,body{{margin:0;background:transparent}}
      .band{{position:fixed;left:0;right:0;bottom:0;height:{band}px;display:flex;align-items:center;justify-content:center;
        padding:0 48px;box-sizing:border-box;font:600 {L['font'] * (0.82 if L['W'] < L['H'] else 1):.0f}px/1.25 "Segoe UI",system-ui,sans-serif;
        color:#f2f3f7;text-align:center;text-wrap:balance}}
      b{{color:#9fb3ff;font-weight:700}}
    </style></head><body><div class="band"><div>{text}</div></div></body></html>"""


def expect(page: Page, sel: str, text: str):
    """Stop if the demo no longer shows what a caption says."""
    got = page.locator(sel).first.inner_text()
    if text not in got:
        sys.exit(f"caption out of date: {sel} shows {got!r}, not {text!r}")


def to_tabs(r: Recorder):
    r.page.evaluate("window.scrollTo({top: document.querySelector('.tabs').offsetTop - 8, behavior: 'smooth'})")
    r.wait(0.8)
    r.mouse_refresh()


def demo_scenes(r: Recorder):
    pg = r.page
    pg.evaluate("window.scrollTo(0, 0)")
    pg.mouse.move(*r.mouse)
    obj = "#r-roles tbody tr:nth-child({}) td:last-child"
    whole = "#r-roles tbody tr:nth-child({}) td:nth-child(2)"

    # Roles: typed query, the rule on hover, then an unseen pair
    r.start("roles")
    r.cue("Can a man ride a horse? Five models answer.")
    r.wait(0.4)
    r.type_into("#f-roles input[name=s]", "man")
    r.move("#sel-rel", 0.5)
    pg.select_option("#sel-rel", "ride")
    r.wait(0.4)
    r.type_into("#f-roles input[name=o]", "horse")
    r.click("#f-roles button")
    r.wait(0.3)
    r.scroll_to("#r-roles table", "end")
    r.move("#r-roles [data-part=object]", 0.6)
    r.cue("Move over a word to see its <b>rule</b>.")
    r.wait(2.4)
    expect(pg, obj.format(1), "1.00")
    expect(pg, obj.format(2), "0.00")
    r.cue("Is a horse something you ride? With rules <b>1.00</b>, facts only <b>0.00</b>.")
    # come down the empty right side of the column, so no hover box opens on the way
    r.move("#r-roles thead th:last-child", 0.5, 0.95)
    r.move(obj.format(1), 0.3, 0.95)
    r.wait(1.4)
    r.move(obj.format(2), 0.4, 0.95)
    r.wait(1.8)
    r.scroll_to("#p-roles", "center")
    r.cue("Is <i>man wear comforter</i> plausible? <b>0.68</b> with rules, <b>0.19</b> without.")
    r.click('#p-roles .chip[data-i="5"]')
    r.wait(0.3)
    r.scroll_to("#r-roles table", "end")
    expect(pg, whole.format(1), "0.68")
    expect(pg, whole.format(2), "0.19")
    r.move("#r-roles thead th:nth-child(2)", 0.5, 0.95)
    r.move(whole.format(1), 0.3, 0.95)
    r.wait(3.0)
    r.stop()
    to_tabs(r)

    # Membership
    r.start("membership")
    r.click('.tabs [data-tab="member"]')
    r.cue("Is a poodle a canine?")
    r.wait(0.3)
    r.click('#p-member .chip[data-i="0"]')
    r.wait(0.3)
    r.scroll_to("#r-member table", "end")
    for i in (3, 4):
        expect(pg, f"#r-member tbody tr:nth-child({i}) td", "1.00")
    r.cue("The membership model says yes, with or without rules: <b>1.00</b>.")
    r.move("#r-member tbody tr:nth-child(3) td:last-child", 0.7, 0.97)
    r.wait(2.8)
    r.stop()
    to_tabs(r)

    # LLM axioms
    r.start("llm")
    r.click('.tabs [data-tab="llm"]')
    r.cue("An LLM (gpt-oss-120b) proposes classes for <i>wear</i>…")
    r.wait(0.3)
    r.click('#p-llm .chip[data-i="0"]')
    r.wait(0.6)
    r.scroll_to("#r-llm table", "end")
    r.wait(0.6)
    kept = pg.evaluate("[...document.querySelectorAll('#r-llm tbody tr')].filter((t) => t.querySelector('[data-symbol=kept-yes]')).map((t) => t.cells[1].innerText)")
    if kept != ["person", "clothing"]:
        sys.exit(f"caption out of date: kept classes are {kept}")
    r.cue("…and only those that pass the checks are kept: <b>person</b>, <b>clothing</b>.")
    r.wait(2.4)
    r.cue("Move over a column name to see what it means.")
    r.move("#r-llm h3", 0.5, 0.61)
    r.move('#r-llm [data-column="Lift"]', 0.4)
    r.wait(2.4)
    r.stop()
    to_tabs(r)

    # Predict the relation
    r.start("predict")
    r.click('.tabs [data-tab="predict"]')
    r.wait(0.3)
    r.cue("Which relation links <i>dog</i> and <i>frisbee</i>? Training counts, the LTN, or both.")
    r.click('#p-predict .chip[data-i="2"]')
    r.wait(0.4)
    r.scroll_to("#r-predict .grid3", "end")
    r.wait(3.2)
    r.stop()
    to_tabs(r)

    # About: the headline result, over the two models it compares
    r.start("about")
    r.click('.tabs [data-tab="about"]')
    r.cue("What each section and each model does is explained in <b>About</b>.")
    r.wait(1.8)
    r.cue("On new examples, rules lift the role scores: subjects <b>0.67 → 0.84</b>, objects <b>0.64 → 0.81</b>.")
    r.scroll_to("#about-models", "center", 1.1)
    r.move("#about-models dt:nth-of-type(1)", 0.6, 0.45)
    r.wait(3.4)
    r.stop()


def record(name: str):
    L = LAYOUTS[name]
    outdir = OUT / name
    outdir.mkdir(parents=True, exist_ok=True)
    for old in [*outdir.glob("*.mp4"), *outdir.glob("cap_*")]:
        old.unlink()
    print(f"[{name}] {L['W']}x{L['H']}")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": round(L["vw"] * L["dsf"]), "height": round(L["vh"] * L["dsf"])},
                                  device_scale_factor=1, color_scheme="light")
        ctx.add_init_script(f"window.__ZOOM = {L['dsf']};" + CURSOR_JS)
        ctx.route("http://demo.local/**", serve)

        # Cards (full frame, no caption band)
        card_ctx = browser.new_context(viewport={"width": L["W"], "height": L["H"]}, device_scale_factor=1)
        cards = {}
        for kind, hold in (("title", 3.6), ("end", 4.4)):
            cp = card_ctx.new_page()
            cr = Recorder(cp, {**L, "vw": L["W"], "vh": L["H"], "dsf": 1}, outdir)
            cp.set_content("<html style='background:#f7f7f5'></html>")
            cr.start(kind, band=False)
            cp.set_content(card_html(kind, L))
            cr.wait(hold)
            cr.stop()
            cards[kind] = cr.scenes[0]
            cp.close()

        page = ctx.new_page()
        page.goto("http://demo.local/")
        page.wait_for_selector("#loading", state="detached", timeout=60000)
        page.wait_for_timeout(300)
        r = Recorder(page, L, outdir)
        r.scenes = [cards["title"]]
        demo_scenes(r)
        r.scenes.append(cards["end"])
        # number the clips in playback order
        for i, s in enumerate(r.scenes):
            new = f"{i:02d}_{s['name']}.mp4"
            if s["clip"] != new:
                (outdir / s["clip"]).rename(outdir / f"tmp_{new}")
                s["clip"] = f"tmp_{new}"
        for s in r.scenes:
            if s["clip"].startswith("tmp_"):
                (outdir / s["clip"]).rename(outdir / s["clip"][4:])
                s["clip"] = s["clip"][4:]

        # Caption overlays (transparent PNG, full frame)
        cap = browser.new_context(viewport={"width": L["W"], "height": L["H"]}, device_scale_factor=1)
        cpage = cap.new_page()
        n = 0
        for s in r.scenes:
            for c in s["cues"]:
                c["png"] = f"cap_{n:02d}.png"
                cpage.set_content(caption_html(c["text"], L))
                cpage.screenshot(path=str(outdir / c["png"]), omit_background=True)
                n += 1
        browser.close()

    edl = {"layout": name, "width": L["W"], "height": L["H"], "fps": FPS, "scenes": r.scenes}
    (outdir / "edl.json").write_text(json.dumps(edl, indent=2, ensure_ascii=False), encoding="utf-8")
    total = sum(s["duration"] for s in r.scenes)
    print(f"[{name}] {len(r.scenes)} clips, {n} captions, {total:.1f}s -> {outdir}")


if __name__ == "__main__":
    if not (SITE / "index.html").exists():
        sys.exit("demo/static_build/ is missing: run python scripts/export_static_demo.py first")
    for name in sys.argv[1:] or list(LAYOUTS):
        record(name)
