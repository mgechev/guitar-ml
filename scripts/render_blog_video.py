"""Render a synchronized 1280x720 MP4 blog explainer video with real guitar audio & model output."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

from guitar_ml.data.hcqt import HcqtConfig, compute_hcqt
from guitar_ml.live.engine import LiveChordEngine

W, H = 1280, 720
FPS = 30
STRINGS = ["E", "A", "D", "G", "B", "e"]

HERO_PATH = Path(
    "/Users/mgechev/.gemini/antigravity/brain/235ee677-4e83-43de-8d5e-f391d66f0c77/"
    "guitar_ml_hero_illustration_1797479659185.jpg"
)
AUDIO_PATH = Path("/Users/mgechev/Projects/blog.mgechev.com/static/assets/guitar-ml/egdb_chords.wav")
OUT_MP4 = Path("/Users/mgechev/Projects/blog.mgechev.com/static/assets/guitar-ml/guitar-ml-demo.mp4")
OUT_POSTER = Path("/Users/mgechev/Projects/blog.mgechev.com/static/assets/guitar-ml/guitar-ml-poster.png")

TEAL = (13, 148, 136)
TEAL_BRIGHT = (100, 223, 204)
BLUE = (37, 99, 235)
PURPLE = (124, 58, 237)
AMBER = (217, 119, 6)
GREEN = (22, 163, 74)
SLATE = (15, 23, 42)
MUTED = (100, 116, 139)
BORDER = (226, 232, 240)
CARD_BG = (248, 250, 252)

CABLE_PTS = [
    (98, 486), (80, 558), (105, 614), (178, 636), (255, 588), (336, 536), (366, 518), (402, 474), (446, 484)
]


def load_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    sans = "/System/Library/Fonts/SFNS.ttf"
    bold = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
    mono = "/System/Library/Fonts/SFNSMono.ttf"
    return {
        "kicker": ImageFont.truetype(mono, 12),
        "title": ImageFont.truetype(bold, 15),
        "small": ImageFont.truetype(sans, 12),
        "mono_sm": ImageFont.truetype(mono, 11),
        "mono_md": ImageFont.truetype(mono, 13),
        "chord": ImageFont.truetype(bold, 28),
        "tag": ImageFont.truetype(bold, 13),
    }


def prepare_base_canvas() -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Composite guitarist + iRig + laptop onto left+center of 1280x720 crisp white canvas."""
    raw = Image.open(HERO_PATH).convert("RGB")
    crop = raw.crop((55, 0, 1135, 756))
    scale = 0.72
    nw, nh = int(crop.width * scale), int(crop.height * scale)
    resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)

    # Softly fade the rightmost 45 px of the desk line into pure white so there's no hard seam
    arr = np.array(resized, dtype=np.float32)
    fade_w = 48
    alpha = np.linspace(1.0, 0.0, fade_w)[None, :, None]
    arr[:, -fade_w:, :] = arr[:, -fade_w:, :] * alpha + 255.0 * (1.0 - alpha)
    resized = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    ox, oy = 4, 128
    base = Image.new("RGB", (W, H), (255, 255, 255))
    base.paste(resized, (ox, oy))

    # Exact inner dark screen bezel measured on the 1280x720 composited canvas
    return base, (491, 308, 718, 495)


def interp_cable(u: float) -> tuple[int, int]:
    """Interpolate a point at normalized progress u in [0, 1] along the guitar-to-laptop cable."""
    segs = len(CABLE_PTS) - 1
    pos = max(0.0, min(1.0, u)) * segs
    idx = min(segs - 1, int(pos))
    t = pos - idx
    x0, y0 = CABLE_PTS[idx]
    x1, y1 = CABLE_PTS[idx + 1]
    return int(x0 + (x1 - x0) * t), int(y0 + (y1 - y0) * t)


def draw_laptop_screen(draw: ImageDraw.ImageDraw, bbox: tuple[int, int, int, int], frame: dict, fonts: dict) -> None:
    """Render live detected chord & 6-string fretboard directly inside the MacBook screen."""
    x0, y0, x1, y1 = bbox
    draw.rectangle([x0, y0, x1, y1], fill=(18, 25, 36))

    sym = frame.get("symbol") or "-"
    chord = sym if sym not in ("—", "N.C.", "") else "-"
    cert = int(round(float(frame.get("confidence", 0.0)) * 100))
    draw.text((x0 + 14, y0 + 10), "LIVE FRETBOARD", fill=TEAL_BRIGHT, font=fonts["mono_sm"])
    draw.text((x0 + 14, y0 + 26), chord, fill=(241, 245, 249), font=fonts["chord"])
    if cert > 0:
        draw.text((x1 - 76, y0 + 12), f"{cert}% conf", fill=TEAL_BRIGHT, font=fonts["mono_sm"])

    # Mini 10-fret 6-string fretboard inside laptop screen
    fx0, fy0 = x0 + 22, y0 + 76
    fret_w, str_gap = 19, 17
    frets = [f if (f is not None and 0 <= f <= 19) else -1 for f in frame["frets"]]
    active_f = [f for f in frets if f > 0]
    if active_f:
        min_f, max_f = min(active_f), min(10, max(active_f))
        bx0 = fx0 + (min_f - 1) * fret_w + 2
        bx1 = fx0 + max_f * fret_w - 2
        draw.rounded_rectangle([bx0, fy0 - 8, bx1, fy0 + 5 * str_gap + 8], radius=6, fill=(20, 62, 66), outline=TEAL_BRIGHT, width=1)

    for f in range(11):
        fx = fx0 + f * fret_w
        draw.line([(fx, fy0), (fx, fy0 + 5 * str_gap)], fill=(226, 232, 240) if f == 0 else (71, 85, 105), width=2 if f == 0 else 1)
    for s in range(6):
        sy = fy0 + (5 - s) * str_gap
        draw.line([(fx0, sy), (fx0 + 10 * fret_w, sy)], fill=(148, 163, 184), width=1)
        draw.text((x0 + 10, sy - 6), STRINGS[s], fill=(148, 163, 184), font=fonts["mono_sm"])
        f = frets[s]
        if 0 <= f <= 10:
            cx = fx0 - 7 if f == 0 else fx0 + int((f - 0.5) * fret_w)
            draw.ellipse([cx - 6, sy - 6, cx + 6, sy + 6], fill=TEAL_BRIGHT, outline=(15, 23, 42), width=1)
            draw.text((cx - 3, sy - 6), str(f), fill=(15, 23, 42), font=fonts["mono_sm"])


def draw_phase_card(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    step: str,
    title: str,
    accent: tuple[int, int, int],
    active: float,
    fonts: dict,
) -> None:
    """Draw one model pipeline phase card with glow border proportional to active intensity."""
    x0, y0, x1, y1 = rect
    bg = (240, 253, 250) if active > 0.55 and accent == TEAL else CARD_BG
    border = accent if active > 0.45 else BORDER
    width = 2 if active > 0.45 else 1
    draw.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=bg, outline=border, width=width)
    # Left accent pill bar
    draw.rounded_rectangle([x0 + 8, y0 + 10, x0 + 12, y1 - 10], radius=2, fill=accent if active > 0.25 else BORDER)
    draw.text((x0 + 20, y0 + 8), step, fill=accent, font=fonts["kicker"])
    draw.text((x0 + 20, y0 + 23), title, fill=SLATE, font=fonts["title"])


def render_hcqt_patch(hcqt: np.ndarray, frame_idx_50hz: int, w: int, h: int) -> Image.Image:
    """Render a crisp live scrolling 6-harmonic CQT strip image."""
    t_end = max(1, min(len(hcqt), frame_idx_50hz + 1))
    t_start = max(0, t_end - 50)
    # Take fundamental (h=1) + 2nd harmonic (h=2) blended for high visual clarity
    band = 0.65 * hcqt[t_start:t_end, 1, :72] + 0.35 * hcqt[t_start:t_end, 2, :72]
    band = np.clip((band + 0.5) / 3.5, 0.0, 1.0)
    if band.shape[0] < 50:
        pad = np.zeros((50 - band.shape[0], 72), dtype=np.float32)
        band = np.vstack([pad, band])
    grid = band.T[::-1, :]  # high pitch on top, time left->right
    rgb = np.zeros((72, 50, 3), dtype=np.uint8)
    rgb[:, :, 0] = (15 + grid * 25).astype(np.uint8)
    rgb[:, :, 1] = (23 + grid * 200).astype(np.uint8)
    rgb[:, :, 2] = (42 + grid * 165).astype(np.uint8)
    return Image.fromarray(rgb).resize((w, h), Image.Resampling.BILINEAR)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    fonts = load_fonts()
    base_canvas, screen_bbox = prepare_base_canvas()

    wav, sr = sf.read(AUDIO_PATH, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    duration = len(wav) / sr

    print("Running real guitar-ml model on egdb_chords.wav...")
    engine = LiveChordEngine(project_root)
    payload = engine.analyze_file(AUDIO_PATH, "egdb_chords", decoder="decoupled_v4", certainty="high")
    frames_50hz = payload.frames

    wav_25k6 = librosa.resample(wav, orig_sr=sr, target_sr=25_600).astype(np.float32)
    hcqt = compute_hcqt(wav_25k6, HcqtConfig())

    num_video_frames = int(round(duration * FPS))
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(AUDIO_PATH),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium",
        "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    recent_chords: list[str] = []
    # Pick a rich active 6-string chord frame for the video poster / OG thumbnail
    best_poster_fi = int(2.2 * FPS)
    best_poly = -1
    for fi_c in range(int(1.8 * FPS), num_video_frames - 10):
        f50_c = min(len(frames_50hz) - 1, int((fi_c / FPS) * 50))
        fr_c = frames_50hz[f50_c]
        poly = sum(1 for fv in fr_c["frets"] if fv is not None and 0 <= fv <= 19)
        if poly > best_poly and fr_c.get("symbol") not in ("—", "-", "N.C.", ""):
            best_poly = poly
            best_poster_fi = fi_c
    poster_frame_idx = best_poster_fi

    for fi in range(num_video_frames):
        t_sec = fi / FPS
        f50 = min(len(frames_50hz) - 1, int(t_sec * 50))
        fr = frames_50hz[f50]
        sym = fr.get("symbol") or "-"
        if sym not in ("—", "-", "N.C.", "") and (not recent_chords or recent_chords[-1] != sym):
            recent_chords.append(sym)
            recent_chords = recent_chords[-4:]

        img = base_canvas.copy()
        draw = ImageDraw.Draw(img)

        # Subtle section header badges across Left / Middle / Right
        headers = [
            (72, 34, "1. LIVE GUITAR INPUT", TEAL),
            (465, 34, "2. iRIG + COMPUTER", BLUE),
            (812, 34, "3. MODEL PHASES (LIVE)", PURPLE),
        ]
        for hx, hy, text, col in headers:
            draw.rounded_rectangle([hx, hy, hx + 215, hy + 28], radius=14, fill=CARD_BG, outline=BORDER, width=1)
            draw.ellipse([hx + 10, hy + 10, hx + 18, hy + 18], fill=col)
            draw.text((hx + 26, hy + 7), text, fill=SLATE, font=fonts["kicker"])

        # Real-time cable pulses driven by waveform amplitude
        s_end = min(len(wav), int(t_sec * sr) + 1024)
        s_start = max(0, s_end - 2048)
        seg = wav[s_start:s_end]
        rms = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0
        if rms > 0.01:
            for k in range(3):
                u = ((t_sec * 1.35) + k / 3.0) % 1.0
                px, py = interp_cable(u)
                r = 5 + int(min(4, rms * 14))
                draw.ellipse([px - r, py - r, px + r, py + r], fill=TEAL_BRIGHT, outline=TEAL, width=2)

        # MacBook live fretboard screen
        draw_laptop_screen(draw, screen_bbox, fr, fonts)

        # Connecting arrows between MacBook (middle) and Model Phases (right)
        sx0, sy0, sx1, sy1 = screen_bbox
        draw.line([(sx1 + 12, sy0 + 42), (796, 132)], fill=TEAL, width=2)
        draw.polygon([(796, 132), (786, 126), (788, 137)], fill=TEAL)
        draw.line([(796, 610), (sx1 + 12, sy1 - 24)], fill=GREEN, width=2)
        draw.polygon([(sx1 + 12, sy1 - 24), (sx1 + 22, sy1 - 29), (sx1 + 20, sy1 - 18)], fill=GREEN)

        # Animated active phase scanner (cycles smoothly through phases 0..4 every 1.4s)
        phase_pos = (t_sec * 3.4) % 5.0
        def act(idx: int) -> float:
            d = min(abs(phase_pos - idx), 5.0 - abs(phase_pos - idx))
            return max(0.0, 1.0 - d * 0.75)

        rx0, rx1 = 804, 1248

        # Phase 1: Raw Voltage Waveform
        p1 = (rx0, 76, rx1, 174)
        draw_phase_card(draw, p1, "PHASE 1 · INPUT", "Raw Pickup Voltage (iRig DI)", BLUE, act(0), fonts)
        wx0, wy_mid, ww = rx0 + 22, 144, 404
        draw.rectangle([wx0, 122, wx0 + ww, 164], fill=(15, 23, 42))
        if len(seg) > 64:
            pts = []
            step = max(1, len(seg) // 100)
            for i, val in enumerate(seg[::step][:100]):
                pts.append((wx0 + 4 + i * 4, int(wy_mid - np.clip(val * 38, -18, 18))))
            draw.line(pts, fill=TEAL_BRIGHT, width=2)

        # Phase 2: 6-Harmonic CQT + Basic Pitch
        p2 = (rx0, 188, rx1, 304)
        draw_phase_card(draw, p2, "PHASE 2 · FREQUENCIES & NOTES", "6-Harmonic CQT + Basic Pitch", TEAL, act(1), fonts)
        hcqt_img = render_hcqt_patch(hcqt, f50, 404, 48)
        img.paste(hcqt_img, (rx0 + 22, 246))
        draw.rectangle([rx0 + 22, 246, rx0 + 426, 294], outline=BORDER, width=1)

        # Phase 3: 2D ResNet + Feature Fusion
        p3 = (rx0, 318, rx1, 418)
        draw_phase_card(draw, p3, "PHASE 3 · TIMBRE FEATURES", "2D ResNet + Basic Pitch Fusion", AMBER, act(2), fonts)
        e_vec = np.mean(np.maximum(0, hcqt[max(0, f50 - 3) : f50 + 1, :, :]), axis=(0, 2))
        for bi in range(16):
            h_val = float(e_vec[bi % 6]) * (0.55 + 0.45 * math.sin(t_sec * 6 + bi))
            bh = int(max(5, min(32, h_val * 22 + 8)))
            bx = rx0 + 24 + bi * 25
            draw.rounded_rectangle([bx, 404 - bh, bx + 17, 404], radius=3, fill=AMBER if bi % 2 == 0 else TEAL)

        # Phase 4: Conformer (Self-Attention + 300ms Conv)
        p4 = (rx0, 432, rx1, 542)
        draw_phase_card(draw, p4, "PHASE 4 · 2s NECK CONTEXT", "Conformer (Self-Attention + Conv)", PURPLE, act(3), fonts)
        ch_list = recent_chords if recent_chords else ["..."]
        for ci, ch_name in enumerate(ch_list):
            cx = rx0 + 30 + ci * 96
            is_cur = ci == len(ch_list) - 1
            draw.rounded_rectangle([cx, 494, cx + 74, 526], radius=7, fill=PURPLE if is_cur else (255, 255, 255), outline=PURPLE, width=1)
            draw.text((cx + 22, 503), ch_name, fill=(255, 255, 255) if is_cur else SLATE, font=fonts["mono_md"])
            if ci < len(ch_list) - 1:
                draw.arc([cx + 37, 476, cx + 133, 506], start=180, end=0, fill=PURPLE, width=2)

        # Phase 5: Output Heads + Viterbi Lock
        p5 = (rx0, 556, rx1, 668)
        draw_phase_card(draw, p5, "PHASE 5 · FRETBOARD OUTPUT", "Output Heads + Viterbi Lock", GREEN, act(4), fonts)
        for s in range(6):
            bx = rx0 + 24 + s * 67
            f_raw = fr["frets"][s]
            active_s = f_raw is not None and 0 <= f_raw <= 19
            draw.rounded_rectangle([bx, 608, bx + 58, 650], radius=7, fill=TEAL if active_s else (255, 255, 255), outline=TEAL if active_s else BORDER, width=1)
            draw.text((bx + 9, 613), STRINGS[s], fill=(204, 251, 241) if active_s else MUTED, font=fonts["mono_sm"])
            draw.text((bx + 26, 624), str(f_raw) if active_s else "x", fill=(255, 255, 255) if active_s else MUTED, font=fonts["title"])

        # Subtle timeline bar at very bottom
        draw.rectangle([0, H - 5, int(W * (fi / max(1, num_video_frames - 1))), H], fill=TEAL)

        if fi == poster_frame_idx:
            img.save(OUT_POSTER)
        proc.stdin.write(img.tobytes())

    proc.stdin.close()
    proc.wait()
    print(f"Rendered video: {OUT_MP4} ({OUT_MP4.stat().st_size / 1024:.1f} KB)")
    print(f"Saved poster:   {OUT_POSTER} ({OUT_POSTER.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
