import sys
import os
import re
import time
import numpy as np
import librosa
import subprocess

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QCheckBox, QComboBox, QTextEdit,
    QFrame, QSpinBox, QProgressBar,
)
from PyQt6.QtCore import Qt, pyqtSignal, QThread
from PyQt6.QtGui import QFont

OUTPUT_DIR = os.path.expanduser("~/Desktop/ClipConverter/output")


def _detect_ffmpeg() -> str:
    """Return the first ffmpeg binary that has the subtitles filter (libass)."""
    candidates = [
        "/opt/homebrew/bin/ffmpeg",   # Apple Silicon Homebrew
        "/usr/local/bin/ffmpeg",       # Intel Homebrew
        "ffmpeg",                      # whatever is on PATH
    ]
    for path in candidates:
        try:
            r = subprocess.run([path, "-filters"], capture_output=True, text=True)
            if "subtitles" in r.stdout + r.stderr:
                return path
        except FileNotFoundError:
            continue
    return "ffmpeg"

FFMPEG = _detect_ffmpeg()

# ── Palette ──────────────────────────────────────────────────────────────────
BG     = "#13131f"
CARD   = "#1c1c2e"
BORDER = "#2a2a45"
ACCENT = "#4361ee"
ACCENT2= "#3451d1"
TEXT   = "#dde1ff"
MUTED  = "#6b6fa8"
RED    = "#f87171"


# ═══════════════════════════════════════════════════════════════════════════ #
#  AudioAnalyzer                                                              #
# ═══════════════════════════════════════════════════════════════════════════ #

class AudioAnalyzer:
    @staticmethod
    def find_best_moments(audio_path: str, num_clips: int, clip_duration: int,
                          log_fn=None) -> list:
        if log_fn:
            log_fn("→ Lade Audio…")
        # sr=None keeps the native sample rate; res_type='kaiser_fast' is much quicker
        y, sr = librosa.load(audio_path, mono=True, sr=None, res_type="kaiser_fast")

        if log_fn:
            log_fn("→ Berechne Energie…")
        # Vectorised: reshape into 1-second frames, sum squares — no Python loop
        hop       = sr
        n_frames  = len(y) // hop
        frames    = y[: n_frames * hop].reshape(n_frames, hop)
        energy    = (frames ** 2).sum(axis=1)

        half  = clip_duration // 2
        total = len(energy)
        peaks, ec = [], energy.copy()
        while len(peaks) < num_clips:
            if not ec.any():
                break
            idx = int(np.argmax(ec))
            s   = max(0, idx - half)
            e   = min(total, idx + half)
            if e - s >= 10:
                peaks.append((s, e, float(energy[idx])))
            ec[max(0, idx - clip_duration): min(len(ec), idx + clip_duration)] = 0
        peaks.sort(key=lambda x: x[0])
        return peaks

    @staticmethod
    def parse_srt_title(srt_path: str, max_words: int = 7) -> str:
        """First meaningful words from an SRT file, used as clip title."""
        try:
            with open(srt_path, encoding='utf-8', errors='replace') as f:
                content = f.read()
            for line in content.split('\n'):
                line = re.sub(r'<[^>]+>', '', line).strip()   # strip html tags
                if line and '-->' not in line and not line.isdigit():
                    words = line.split()[:max_words]
                    if words:
                        return ' '.join(words)
        except Exception:
            pass
        return ""


def _build_ass(srt_path: str, ass_path: str, vertical: bool) -> None:
    """Convert SRT → styled ASS: max 4 words per entry, white box, black text."""
    w, h      = (1080, 1920) if vertical else (1920, 1080)
    margin_v  = 220         if vertical else 120
    fontsize  = 56

    header = (
        f"[Script Info]\nScriptType: v4.00+\nPlayResX: {w}\nPlayResY: {h}\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,Arial,{fontsize},"
        "&H00000000,&H00FFFFFF,&H00FFFFFF,&H00FFFFFF,"   # black text, white box
        # BorderStyle=3 = opaque box; Outline=4 gives padding (required for box to render)
        f"0,0,0,0,100,100,0,0,3,4,0,2,10,10,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    def _ts(s: str) -> float:
        s = s.strip().replace(',', '.')
        h, m, rest = s.split(':')
        return int(h) * 3600 + int(m) * 60 + float(rest)

    def _fmt(sec: float) -> str:
        hh = int(sec // 3600)
        mm = int((sec % 3600) // 60)
        ss = sec % 60
        return f"{hh}:{mm:02d}:{ss:05.2f}"

    with open(srt_path, encoding='utf-8', errors='replace') as f:
        content = f.read()

    entries = []
    for block in re.split(r'\n\s*\n', content.strip()):
        lines = block.strip().split('\n')
        if len(lines) < 3:
            continue
        m = re.match(r'(.+?)\s*-->\s*(.+)', lines[1])
        if not m:
            continue
        t0  = _ts(m.group(1))
        t1  = _ts(m.group(2))
        txt = re.sub(r'<[^>]+>', '', ' '.join(lines[2:])).strip()
        words = txt.split()
        if not words:
            continue
        chunks = [words[i:i + 4] for i in range(0, len(words), 4)]
        dur    = t1 - t0
        for j, chunk in enumerate(chunks):
            cs = t0 + dur * j       / len(chunks)
            ce = t0 + dur * (j + 1) / len(chunks)
            entries.append((cs, ce, ' '.join(chunk)))

    with open(ass_path, 'w', encoding='utf-8') as f:
        f.write(header)
        for t0, t1, text in entries:
            f.write(f"Dialogue: 0,{_fmt(t0)},{_fmt(t1)},Default,,0,0,0,,{text}\n")


def _save_transcript(srt_path: str, txt_path: str) -> None:
    """Write plain-text transcript (no timestamps) from SRT."""
    try:
        with open(srt_path, encoding='utf-8', errors='replace') as f:
            content = f.read()
        words = []
        for block in re.split(r'\n\s*\n', content.strip()):
            lines = block.strip().split('\n')
            for line in lines[2:]:
                text = re.sub(r'<[^>]+>', '', line).strip()
                if text:
                    words.append(text)
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(' '.join(words) + '\n')
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════════════════ #
#  VideoProcessor                                                             #
# ═══════════════════════════════════════════════════════════════════════════ #

class VideoProcessor:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self._proc: subprocess.Popen | None = None

    def kill(self):
        if self._proc:
            try:
                self._proc.kill()
            except Exception:
                pass

    def _run(self, cmd: list, cwd: str | None = None) -> tuple[int, str]:
        self._proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd
        )
        _, err = self._proc.communicate()
        rc = self._proc.returncode
        self._proc = None
        return rc, err.decode(errors="replace")

    def download(self, url: str, dest: str) -> tuple[int, str]:
        return self._run([
            "yt-dlp", "-f",
            "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "--merge-output-format", "mp4",
            "-o", dest, "--no-playlist", url,
        ])

    def extract_audio(self, video: str, dest: str) -> int:
        rc, _ = self._run([FFMPEG, "-y", "-i", video, "-ac", "1", "-ar", "22050", dest])
        return rc

    def cut(self, video: str, dest: str, start: int, duration: int) -> int:
        rc, _ = self._run([
            FFMPEG, "-y", "-ss", str(start), "-i", video,
            "-t", str(duration),
            "-c:v", "libx264", "-crf", "23", "-preset", "fast",
            "-c:a", "aac", "-b:a", "192k", dest,
        ])
        return rc

    def reformat(self, src: str, dest: str, vf: str) -> int:
        rc, _ = self._run([
            FFMPEG, "-y", "-i", src, "-vf", vf,
            "-c:v", "libx264", "-crf", "23", "-preset", "fast",
            "-c:a", "aac", "-b:a", "192k", dest,
        ])
        return rc

    def transcribe(self, video: str) -> tuple[int, str | None]:
        rc, _ = self._run([
            "whisper", video, "--model", "small",
            "--output_format", "srt", "--output_dir", self.output_dir,
        ])
        base = os.path.splitext(os.path.basename(video))[0]
        srt  = os.path.join(self.output_dir, base + ".srt")
        return rc, (srt if os.path.exists(srt) else None)

    def burn_subs(self, video: str, srt: str, dest: str,
                  vertical: bool = True) -> tuple[int, str]:
        ass = srt.replace('.srt', '_styled.ass')
        _build_ass(srt, ass, vertical)
        ass_escaped = ass.replace('\\', '\\\\').replace(':', '\\:')
        vf = f"ass={ass_escaped}"

        return self._run([
            FFMPEG, "-y", "-i", video,
            "-vf", vf,
            "-c:v", "libx264", "-crf", "23", "-preset", "fast",
            "-c:a", "aac", "-b:a", "192k", dest,
        ])

    def mux_subs_soft(self, video: str, srt: str, dest: str) -> tuple[int, str]:
        """Fallback when libass is unavailable: embed SRT as a soft subtitle track."""
        return self._run([
            FFMPEG, "-y",
            "-i", video, "-i", srt,
            "-c:v", "copy", "-c:a", "copy", "-c:s", "mov_text",
            "-map", "0:v", "-map", "0:a", "-map", "1:s",
            dest,
        ])


# ═══════════════════════════════════════════════════════════════════════════ #
#  PipelineWorker                                                             #
# ═══════════════════════════════════════════════════════════════════════════ #

class PipelineWorker(QThread):
    sig_log      = pyqtSignal(str)
    sig_step     = pyqtSignal(str)
    sig_progress = pyqtSignal(int, int)   # value, maximum
    sig_done     = pyqtSignal(bool)

    def __init__(self, url: str, num_clips: int, clip_duration: int,
                 use_subs: bool, vertical: bool):
        super().__init__()
        self.url           = url
        self.num_clips     = num_clips
        self.clip_duration = clip_duration
        self.use_subs      = use_subs
        self.vertical      = vertical
        self._cancel       = False
        self._paused       = False
        self.proc          = VideoProcessor(OUTPUT_DIR)

    def cancel(self):
        self._cancel = True
        self.proc.kill()

    def toggle_pause(self) -> bool:
        self._paused = not self._paused
        return self._paused

    def _tick(self, label: str, done: int, total: int):
        self.sig_step.emit(label)
        self.sig_progress.emit(done, total)

    def _gate(self) -> bool:
        """Block while paused; return True if cancelled."""
        while self._paused and not self._cancel:
            time.sleep(0.1)
        return self._cancel

    def _abort(self):
        self.sig_log.emit("🛑 Abgebrochen.")
        self.sig_done.emit(False)

    def run(self):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        self.sig_log.emit(f"→ ffmpeg: {FFMPEG}")
        raw   = os.path.join(OUTPUT_DIR, "raw.mp4")
        audio = os.path.join(OUTPUT_DIR, "audio.wav")
        spc   = 4 if self.use_subs else 2
        total = 3 + self.num_clips * spc
        done  = 0

        vf = (
            "scale=1080:1920:force_original_aspect_ratio=decrease,"
            "pad=1080:1920:(ow-iw)/2:(oh-ih)/2"
            if self.vertical else
            "scale=1920:1080:force_original_aspect_ratio=decrease,"
            "pad=1920:1080:(ow-iw)/2:(oh-ih)/2"
        )

        # 1 ─ Download
        self._tick("⏬  Video herunterladen…", done, total)
        self.sig_log.emit("→ Download startet…")
        rc, err = self.proc.download(self.url, raw)
        if self._gate(): return self._abort()
        if rc != 0:
            self.sig_log.emit("❌ Download fehlgeschlagen:\n" + err)
            return self.sig_done.emit(False)
        done += 1
        self._tick("✅  Download fertig", done, total)
        self.sig_log.emit("✅ Download fertig.")
        if self._gate(): return self._abort()

        # 2 ─ Audio extrahieren
        self._tick("🎵  Audio extrahieren…", done, total)
        self.sig_log.emit("→ Extrahiere Audio…")
        if self.proc.extract_audio(raw, audio) != 0:
            self.sig_log.emit("❌ Audio-Extraktion fehlgeschlagen.")
            return self.sig_done.emit(False)
        if self._gate(): return self._abort()
        done += 1
        self._tick("✅  Audio extrahiert", done, total)
        self.sig_log.emit("✅ Audio extrahiert.")
        if self._gate(): return self._abort()

        # 3 ─ Analyse
        self._tick("🔍  Beste Momente analysieren…", done, total)
        moments = AudioAnalyzer.find_best_moments(
            audio, self.num_clips, self.clip_duration,
            log_fn=self.sig_log.emit,
        )
        done += 1
        self._tick(f"✅  {len(moments)} Momente gefunden", done, total)
        self.sig_log.emit(f"✅ {len(moments)} beste Momente gefunden!")
        if os.path.exists(audio):
            os.remove(audio)
        if self._gate(): return self._abort()

        # 4+ ─ Clips
        for i, (start, end, _) in enumerate(moments):
            n       = i + 1
            dur     = end - start
            cut_f   = os.path.join(OUTPUT_DIR, f"clip_{n}_cut.mp4")
            fmt_f   = os.path.join(OUTPUT_DIR, f"clip_{n}_formatted.mp4")
            final_f = os.path.join(OUTPUT_DIR, f"clip_{n}_final.mp4")

            self.sig_log.emit(f"\n─── Clip {n}/{len(moments)} | {start}s – {end}s ───")

            # Cut
            self._tick(f"✂️   Clip {n}/{len(moments)}: Schneiden…", done, total)
            if self.proc.cut(raw, cut_f, start, dur) != 0 or not os.path.exists(cut_f):
                self.sig_log.emit(f"❌ Clip {n}: Schneiden fehlgeschlagen.")
                done += spc
                continue
            done += 1
            if self._gate(): return self._abort()

            # Reformat
            self._tick(f"🎨  Clip {n}/{len(moments)}: Formatieren…", done, total)
            rc = self.proc.reformat(cut_f, fmt_f, vf)
            if os.path.exists(cut_f):
                os.remove(cut_f)
            if rc != 0 or not os.path.exists(fmt_f):
                self.sig_log.emit(f"❌ Clip {n}: Formatieren fehlgeschlagen.")
                done += spc - 1
                continue
            done += 1
            if self._gate(): return self._abort()

            if self.use_subs:
                # Transcribe
                self._tick(f"🎤  Clip {n}/{len(moments)}: Transkribieren…", done, total)
                self.sig_log.emit(f"→ Whisper transkribiert Clip {n}…")
                rc, srt = self.proc.transcribe(fmt_f)
                self.sig_log.emit(f"→ Exit {rc} | SRT: {'✓' if srt else '✗'}")
                done += 1
                if self._gate(): return self._abort()

                # Save plain-text transcript
                if rc == 0 and srt:
                    txt = os.path.join(OUTPUT_DIR, f"clip_{n}_transcript.txt")
                    _save_transcript(srt, txt)
                    self.sig_log.emit(f"→ Transkript gespeichert: clip_{n}_transcript.txt")

                # Burn subtitles
                self._tick(f"📝  Clip {n}/{len(moments)}: Untertitel einbrennen…", done, total)
                if rc == 0 and srt:
                    rc2, err2 = self.proc.burn_subs(fmt_f, srt, final_f,
                                                    vertical=self.vertical)
                    if rc2 != 0 or not os.path.exists(final_f):
                        if "No such filter" in err2:
                            self.sig_log.emit("⚠️ libass fehlt – versuche Soft-Subs…")
                            rc3, err3 = self.proc.mux_subs_soft(fmt_f, srt, final_f)
                            if rc3 == 0 and os.path.exists(final_f):
                                self.sig_log.emit("✅ Soft-Subs eingebettet (kein Burn-in).")
                                self.sig_log.emit("   Für echte Untertitel: brew tap homebrew-ffmpeg/ffmpeg")
                                self.sig_log.emit("   && brew install homebrew-ffmpeg/ffmpeg/ffmpeg --with-libass")
                                if os.path.exists(fmt_f):
                                    os.remove(fmt_f)
                            else:
                                self.sig_log.emit("⚠️ Auch Soft-Subs fehlgeschlagen, speichere ohne.")
                                if os.path.exists(fmt_f):
                                    os.rename(fmt_f, final_f)
                        else:
                            self.sig_log.emit("⚠️ Untertitel-Fehler, speichere ohne.")
                            self.sig_log.emit("stderr: " + err2[-400:])
                            if os.path.exists(fmt_f):
                                os.rename(fmt_f, final_f)
                    else:
                        self.sig_log.emit("✅ Untertitel eingefügt.")
                        if os.path.exists(fmt_f):
                            os.remove(fmt_f)
                else:
                    self.sig_log.emit("⚠️ SRT fehlt – speichere ohne Untertitel.")
                    if os.path.exists(fmt_f):
                        os.rename(fmt_f, final_f)
                done += 1
                if self._gate(): return self._abort()
            else:
                if os.path.exists(fmt_f):
                    os.rename(fmt_f, final_f)

            self.sig_log.emit(f"✅ Clip {n} fertig!")
            self._tick(f"✅  Clip {n}/{len(moments)} fertig", done, total)
            # raw.mp4 no longer needed after the last clip is cut
            if n == len(moments) and os.path.exists(raw):
                os.remove(raw)

        # Remove any leftover srt / ass files
        for fname in os.listdir(OUTPUT_DIR):
            if fname.endswith('.srt') or fname.endswith('.ass'):
                os.remove(os.path.join(OUTPUT_DIR, fname))
        self.sig_log.emit("🧹 Temporäre Dateien gelöscht.")

        self._tick("🎉  Alle Clips fertig!", total, total)
        self.sig_log.emit(f"\n📁 Gespeichert in: {OUTPUT_DIR}")
        self.sig_log.emit("👉 Jetzt auf TikTok / Instagram / YouTube hochladen.")
        self.sig_done.emit(True)


# ═══════════════════════════════════════════════════════════════════════════ #
#  Stylesheet                                                                 #
# ═══════════════════════════════════════════════════════════════════════════ #

STYLESHEET = f"""
QMainWindow, QWidget {{
    background-color: {BG};
    color: {TEXT};
    font-family: "Helvetica Neue", Arial;
    font-size: 13px;
}}
QFrame#card {{
    background-color: {CARD};
    border: 1px solid {BORDER};
    border-radius: 12px;
}}
QLabel#heading {{
    color: {TEXT};
    font-size: 22px;
    font-weight: bold;
    letter-spacing: -0.5px;
}}
QLabel#subheading {{
    color: {MUTED};
    font-size: 13px;
}}
QLabel#field-label {{
    color: {MUTED};
    font-size: 11px;
    font-weight: bold;
}}
QLabel#step-text {{
    color: {TEXT};
    font-size: 13px;
    font-weight: 600;
}}
QLineEdit {{
    background-color: {BG};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 7px;
    padding: 6px 10px;
}}
QLineEdit:focus {{
    border: 1px solid {ACCENT};
}}
QSpinBox {{
    background-color: {BG};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 7px;
    padding: 4px 6px;
}}
QSpinBox:focus {{
    border: 1px solid {ACCENT};
}}
QSpinBox::up-button, QSpinBox::down-button {{
    background-color: {BORDER};
    border-radius: 3px;
    width: 16px;
}}
QComboBox {{
    background-color: {BG};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 7px;
    padding: 5px 10px;
}}
QComboBox:focus {{
    border: 1px solid {ACCENT};
}}
QComboBox::drop-down {{
    border: none;
    padding-right: 6px;
}}
QCheckBox {{
    color: {TEXT};
    spacing: 8px;
}}
QCheckBox::indicator {{
    width: 17px;
    height: 17px;
    border-radius: 4px;
    border: 1px solid {BORDER};
    background-color: {BG};
}}
QCheckBox::indicator:checked {{
    background-color: {ACCENT};
    border: 1px solid {ACCENT};
}}
QProgressBar {{
    background-color: {BG};
    border: 1px solid {BORDER};
    border-radius: 7px;
    text-align: center;
    color: {TEXT};
    font-size: 11px;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {ACCENT}, stop:1 #7c3aed);
    border-radius: 6px;
}}
QPushButton#btn-start {{
    background-color: {ACCENT};
    color: white;
    border: none;
    border-radius: 8px;
    font-size: 14px;
    font-weight: bold;
}}
QPushButton#btn-start:hover {{
    background-color: {ACCENT2};
}}
QPushButton#btn-start:disabled {{
    background-color: {BORDER};
    color: {MUTED};
}}
QPushButton#btn-pause {{
    background-color: {BORDER};
    color: {TEXT};
    border: none;
    border-radius: 8px;
    font-size: 13px;
}}
QPushButton#btn-pause:hover {{
    background-color: #3e3e60;
}}
QPushButton#btn-pause:disabled {{
    color: {MUTED};
}}
QPushButton#btn-cancel {{
    background-color: #2a1515;
    color: {RED};
    border: 1px solid #4a2020;
    border-radius: 8px;
    font-size: 13px;
}}
QPushButton#btn-cancel:hover {{
    background-color: #3a1e1e;
}}
QPushButton#btn-cancel:disabled {{
    background-color: {BORDER};
    color: {MUTED};
    border: 1px solid {BORDER};
}}
QTextEdit {{
    background-color: {BG};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 8px;
    font-family: "Menlo", "Consolas", monospace;
    font-size: 11px;
    padding: 6px;
}}
QScrollBar:vertical {{
    background: {BG};
    width: 7px;
    border-radius: 3px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {BORDER};
    border-radius: 3px;
    min-height: 24px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
"""


# ═══════════════════════════════════════════════════════════════════════════ #
#  ClipConverterApp                                                           #
# ═══════════════════════════════════════════════════════════════════════════ #

class ClipConverterApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ClipConverter")
        self.setFixedSize(720, 790)
        self._worker: PipelineWorker | None = None
        self._paused = False
        self._build_ui()
        self.setStyleSheet(STYLESHEET)

    # ── helpers ──────────────────────────────────────────────────────────────

    def _card(self, spacing: int = 12, margins=(16, 14, 16, 14)):
        frame = QFrame()
        frame.setObjectName("card")
        layout = QVBoxLayout(frame)
        layout.setSpacing(spacing)
        layout.setContentsMargins(*margins)
        return frame, layout

    def _lbl(self, text: str, obj: str = "") -> QLabel:
        w = QLabel(text)
        if obj:
            w.setObjectName(obj)
        return w

    # ── build UI ─────────────────────────────────────────────────────────────

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        main = QVBoxLayout(root)
        main.setSpacing(12)
        main.setContentsMargins(20, 18, 20, 18)

        # Header
        main.addWidget(self._lbl("🎬  ClipConverter", "heading"),
                       alignment=Qt.AlignmentFlag.AlignCenter)
        main.addWidget(self._lbl("Virale Clips automatisch aus YouTube-Videos erstellen", "subheading"),
                       alignment=Qt.AlignmentFlag.AlignCenter)
        main.addSpacing(2)

        # ── Input card ───────────────────────────────────────────────────────
        inp_card, inp_lay = self._card()
        inp_lay.addWidget(self._lbl("YOUTUBE URL", "field-label"))
        self.entry_url = QLineEdit()
        self.entry_url.setPlaceholderText("https://www.youtube.com/watch?v=...")
        self.entry_url.setFixedHeight(38)
        inp_lay.addWidget(self.entry_url)

        row = QHBoxLayout()
        row.setSpacing(18)

        for label, attr, lo, hi, val, w in [
            ("ANZAHL CLIPS",   "spin_clips",    1,  20,  5, 70),
            ("CLIP-LÄNGE (s)", "spin_duration", 10, 180, 45, 70),
        ]:
            col = QVBoxLayout()
            col.setSpacing(4)
            col.addWidget(self._lbl(label, "field-label"))
            spin = QSpinBox()
            spin.setRange(lo, hi)
            spin.setValue(val)
            spin.setFixedWidth(w)
            setattr(self, attr, spin)
            col.addWidget(spin)
            row.addLayout(col)

        fmt_col = QVBoxLayout()
        fmt_col.setSpacing(4)
        fmt_col.addWidget(self._lbl("FORMAT", "field-label"))
        self.dropdown_format = QComboBox()
        self.dropdown_format.addItems(["9:16  (TikTok / Reels / Shorts)", "16:9  (YouTube)"])
        self.dropdown_format.setFixedWidth(240)
        fmt_col.addWidget(self.dropdown_format)
        row.addLayout(fmt_col)
        row.addStretch()
        inp_lay.addLayout(row)

        self.checkbox_subtitles = QCheckBox("Untertitel automatisch hinzufügen  (Whisper KI)")
        self.checkbox_subtitles.setChecked(True)
        inp_lay.addWidget(self.checkbox_subtitles)
        main.addWidget(inp_card)

        # ── Progress card ────────────────────────────────────────────────────
        prog_card, prog_lay = self._card(spacing=8)
        self.lbl_step = self._lbl("Bereit.", "step-text")
        prog_lay.addWidget(self.lbl_step)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(20)
        self.progress_bar.setFormat("%p%")
        prog_lay.addWidget(self.progress_bar)
        main.addWidget(prog_card)

        # ── Buttons ──────────────────────────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        self.btn_start = QPushButton("▶  Starten")
        self.btn_start.setObjectName("btn-start")
        self.btn_start.setFixedHeight(44)
        self.btn_start.clicked.connect(self.on_start)
        btn_row.addWidget(self.btn_start, stretch=3)

        self.btn_pause = QPushButton("⏸  Pause")
        self.btn_pause.setObjectName("btn-pause")
        self.btn_pause.setFixedHeight(44)
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self.on_pause)
        btn_row.addWidget(self.btn_pause, stretch=1)

        self.btn_cancel = QPushButton("⏹  Abbrechen")
        self.btn_cancel.setObjectName("btn-cancel")
        self.btn_cancel.setFixedHeight(44)
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.on_cancel)
        btn_row.addWidget(self.btn_cancel, stretch=1)

        main.addLayout(btn_row)

        # ── Log card ─────────────────────────────────────────────────────────
        log_card, log_lay = self._card()
        log_lay.addWidget(self._lbl("LOG", "field-label"))
        self.textbox = QTextEdit()
        self.textbox.setReadOnly(True)
        self.textbox.setMinimumHeight(220)
        log_lay.addWidget(self.textbox)
        main.addWidget(log_card)

    # ── slots ─────────────────────────────────────────────────────────────────

    def on_start(self):
        url = self.entry_url.text().strip()
        if not url:
            self.lbl_step.setText("⚠️  Bitte eine YouTube URL eingeben!")
            return
        self.textbox.clear()
        self.progress_bar.setValue(0)
        self._paused = False
        self.btn_start.setEnabled(False)
        self.btn_pause.setEnabled(True)
        self.btn_cancel.setEnabled(True)
        self.btn_pause.setText("⏸  Pause")

        self._worker = PipelineWorker(
            url=url,
            num_clips=self.spin_clips.value(),
            clip_duration=self.spin_duration.value(),
            use_subs=self.checkbox_subtitles.isChecked(),
            vertical="9:16" in self.dropdown_format.currentText(),
        )
        self._worker.sig_log.connect(self._append_log)
        self._worker.sig_step.connect(self.lbl_step.setText)
        self._worker.sig_progress.connect(self._set_progress)
        self._worker.sig_done.connect(self._on_done)
        self._worker.start()

    def on_pause(self):
        if not self._worker:
            return
        self._paused = self._worker.toggle_pause()
        self.btn_pause.setText("▶  Weiter" if self._paused else "⏸  Pause")

    def on_cancel(self):
        if self._worker:
            self._worker.cancel()
        self.btn_cancel.setEnabled(False)

    def _append_log(self, text: str):
        self.textbox.append(text)
        sb = self.textbox.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _set_progress(self, value: int, maximum: int):
        if maximum > 0:
            self.progress_bar.setValue(int(value / maximum * 100))

    def _on_done(self, success: bool):
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_cancel.setEnabled(False)
        self._paused = False
        self.btn_pause.setText("⏸  Pause")
        if success:
            self.progress_bar.setValue(100)


# ═══════════════════════════════════════════════════════════════════════════ #
#  Entry point                                                                #
# ═══════════════════════════════════════════════════════════════════════════ #

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ClipConverterApp()
    window.show()
    sys.exit(app.exec())
