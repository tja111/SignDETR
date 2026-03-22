import os
import sys
import time
import threading
from pathlib import Path
import subprocess
import json

import cv2
import torch
import albumentations as A
try:
    from albumentations.pytorch import ToTensorV2 as A_ToTensorV2
except Exception:
    A_ToTensorV2 = getattr(A, "ToTensorV2")

from PIL import Image, ImageTk

from model import DETR
from utils.setup import get_colors
from utils.boxes import rescale_bboxes
from core.smoothing import SmoothingBuffer
from core.playback import text_to_sequence
from services.tts import TTSWorker

import tkinter as tk
from tkinter import ttk, messagebox

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
ASSETS_ICON = ASSETS_DIR / "icon.ico"
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
VENV_PYTHONW = PROJECT_ROOT / ".venv" / "Scripts" / "pythonw.exe"

ALPHABET_CKPT = "checkpoints/alphabet_model.pt"
WORDS_CKPT = "checkpoints/words/words_model.pt"
WORD_CLASSES = [
    "Hello", "Help", "Iloveyou", "My_Name_IS",
    "No", "Please", "Sorry", "ThankYou", "Where", "Yes"
]

PREVIEW_W = 520
PREVIEW_H = 300
HIDE_CONSOLE = True
MAX_HISTORY_CHIPS = 30


def resource_path(relative_path: str) -> str:
    base = getattr(sys, "_MEIPASS", None) or PROJECT_ROOT
    return str(Path(base, relative_path))


class SignBridgeApp:
    def __init__(self, root: tk.Tk, cam_index: int = 0):
        self.root = root
        self.cam_index = cam_index
        self.root.title("SignBridge")
        try:
            if ASSETS_ICON.exists():
                self.root.iconbitmap(default=str(ASSETS_ICON))
        except Exception:
            pass

        # State
        self.running = False
        self.thread = None
        self.cap = None
        self.photo = None
        self.preview_target_w = PREVIEW_W
        self.preview_target_h = PREVIEW_H
        self.resize_pending = False
        self.output_text = tk.StringVar(value="")
        self.detected_text = tk.StringVar(value="Detected: —")
        self.history_chips = []
        self.playback_chips = []
        self.render_interval = 1.0 / 30.0
        self._last_render_ts = 0.0
        self._fps_ts = time.time()
        self._fps_frames = 0
        self._fps_value = 0.0
        self.eval_mode = tk.BooleanVar(value=False)
        self.cv_preview = tk.BooleanVar(value=False)
        self.cv_window_name = "SignBridge Preview"
        self._photo_cache = []

        self._model_loading = False
        self._model_lock = threading.Lock()
        self.active_mode = "alphabet"
        self.active_model = None
        self.active_classes = None
        self.active_colors = None
        self._alphabet_model = None
        self._words_model = None
        self._alphabet_classes = None
        self._words_classes = None
        self._alphabet_colors = None
        self._words_colors = None

        self.final_output = ""
        self.current_word = ""
        self.last_commit_letter = None
        self.last_commit_ts = 0.0
        self.last_accept_ts = None
        self.repeat_gap = 0.45
        self.repeat_cooldown = 1.0
        self.no_det_gap = 0.20
        self.min_streak = 6
        self.min_stable_ms = 350
        self.idle_timeout = 1.0
        self.last_seen_label = None
        self.streak = 0
        self.stable_since = 0.0
        self.last_none_ts = None
        self.rearm_ready = False
        self.auto_speak = tk.BooleanVar(value=False)
        self._last_auto_speak_ts = 0.0
        self._auto_speak_idle = 2.5  # seconds of silence before auto-speaking

        # Words-mode confidence accumulator
        # Each frame the model's best prediction is added to its score bucket;
        # all buckets decay each frame so stale evidence fades away.  When a
        # bucket crosses _word_commit_thresh the word is committed.
        self._word_scores: dict = {}      # label -> accumulated score
        self._word_commit_ts: dict = {}   # label -> last commit timestamp
        self._word_commit_thresh = 3.5    # total accumulated score to commit
        self._word_decay = 0.82           # per-frame score decay (~0.82^15 ≈ 0.05)
        self._word_cooldown = 2.0         # seconds before same word can commit again
        self._word_min_conf = 0.20        # minimum raw confidence to accumulate

        # Temporal smoothing and TTS
        self.smoother = SmoothingBuffer(window=9, switch_votes=3, min_conf=0.5)
        self.tts = TTSWorker()
        self.tts.start()

        # Model & transforms
        self.transforms = A.Compose([
            A.Resize(224, 224),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            A_ToTensorV2(),
        ])
        self.model = None
        self.CLASSES = []
        self.COLORS = []

        self._build_ui()
        self.set_mode("alphabet")

        self.root.bind_all("<space>", self._on_space)
        self.root.bind_all("<Return>", self._on_enter)
        self.root.bind_all("<BackSpace>", self._on_backspace)
        self.root.bind_all("<Control-BackSpace>", self._on_ctrl_backspace)
        self.root.bind_all("<c>", self._on_clear_key)
        self.root.bind_all("<C>", self._on_clear_key)

    def _build_ui(self):
        paned = ttk.Panedwindow(self.root, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=12, pady=12)

        left = ttk.LabelFrame(paned, text="Sign Recognition")
        right = ttk.LabelFrame(paned, text="Output Text")
        paned.add(left, weight=1)
        paned.add(right, weight=1)

        self.preview = tk.Canvas(left, width=PREVIEW_W, height=PREVIEW_H, bg="#000000", highlightthickness=0)
        self.preview.pack(fill="both", expand=True, padx=8, pady=8)
        self.preview_image_id = None
        self.preview.bind("<Configure>", self._on_preview_resize)

        controls = ttk.Frame(left)
        controls.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Label(controls, textvariable=self.detected_text).pack(side="left")
        ttk.Button(controls, text="🔊 Speak", command=self.on_speak).pack(side="left", padx=(12, 6))
        ttk.Button(controls, text="🗑️ Clear", command=self.on_clear).pack(side="left", padx=6)
        ttk.Checkbutton(controls, text="Auto-Speak", variable=self.auto_speak).pack(side="left", padx=8)

        self.word_progress = ttk.Progressbar(left, orient="horizontal", mode="determinate", maximum=100, value=0)
        self.word_progress.pack(fill="x", padx=8, pady=(0, 4))

        self.output_lbl = ttk.Label(right, textvariable=self.output_text, anchor="nw", wraplength=520, font=("Segoe UI", 16))
        self.output_lbl.pack(fill="both", expand=True, padx=8, pady=8)
        right.bind("<Configure>", lambda e: self.output_lbl.configure(wraplength=max(200, e.width - 16)))
        ttk.Button(right, text="💾 Save Transcript", command=self.on_save).pack(anchor="se", padx=8, pady=(0, 8))

        comms = ttk.LabelFrame(self.root, text="Hearing to Deaf Communication")
        comms.pack(fill="x", padx=12, pady=(0, 12))
        self.input_text = tk.StringVar(value="")
        ttk.Entry(comms, textvariable=self.input_text).pack(side="left", fill="x", expand=True, padx=8, pady=8)
        ttk.Button(comms, text="🎙️ Voice", command=self.on_voice).pack(side="right", padx=8, pady=8)
        ttk.Button(comms, text="👁️ Show Signs", command=self.on_show_signs).pack(side="right", padx=8, pady=8)

        playback = ttk.LabelFrame(self.root, text="Playback Sequence")
        playback.pack(fill="x", padx=12, pady=(0, 12))
        self.playback_canvas = tk.Canvas(playback, height=56, highlightthickness=0)
        self.playback_canvas.pack(side="top", fill="x", expand=True, padx=8, pady=8)
        self.playback_scroll = ttk.Scrollbar(playback, orient="horizontal", command=self.playback_canvas.xview)
        self.playback_scroll.pack(side="bottom", fill="x")
        self.playback_canvas.configure(xscrollcommand=self.playback_scroll.set)
        self.playback_inner = ttk.Frame(self.playback_canvas)
        self.playback_canvas.create_window((0, 0), window=self.playback_inner, anchor="nw")
        self.playback_inner.bind("<Configure>", lambda e: self.playback_canvas.configure(scrollregion=self.playback_canvas.bbox("all")))

        hist = ttk.LabelFrame(self.root, text="Sign History")
        hist.pack(fill="x", padx=12, pady=(0, 12))
        self.history_canvas = tk.Canvas(hist, height=56, highlightthickness=0)
        self.history_canvas.pack(side="top", fill="x", expand=True, padx=8, pady=8)
        self.history_scroll = ttk.Scrollbar(hist, orient="horizontal", command=self.history_canvas.xview)
        self.history_scroll.pack(side="bottom", fill="x")
        self.history_canvas.configure(xscrollcommand=self.history_scroll.set)
        self.history_inner = ttk.Frame(self.history_canvas)
        self.history_canvas.create_window((0, 0), window=self.history_inner, anchor="nw")
        self.history_inner.bind("<Configure>", lambda e: self.history_canvas.configure(scrollregion=self.history_canvas.bbox("all")))

        toolbar = ttk.Frame(self.root)
        toolbar.pack(fill="x", padx=12, pady=(0, 12))
        ttk.Label(toolbar, text="Camera:").pack(side="left")
        self.cam_var = tk.StringVar(value=str(self.cam_index))
        ttk.Combobox(toolbar, textvariable=self.cam_var, values=["0", "1", "2", "3"], width=3, state="readonly").pack(side="left", padx=4)
        ttk.Label(toolbar, text="Backend:").pack(side="left", padx=(8, 2))
        self.backend_var = tk.StringVar(value="DirectShow")
        ttk.Combobox(toolbar, textvariable=self.backend_var, values=["Default", "DirectShow", "MSMF"], width=10, state="readonly").pack(side="left")
        ttk.Label(toolbar, text="Res:").pack(side="left", padx=(8, 2))
        self.res_var = tk.StringVar(value="640x480")
        ttk.Combobox(toolbar, textvariable=self.res_var, values=["640x480", "1280x720"], width=9, state="readonly").pack(side="left")
        self.mode_var = tk.BooleanVar(value=False)
        self.mode_toggle_btn = ttk.Button(toolbar, text="Mode: Alphabet", command=self._on_mode_toggle, width=16)
        self.mode_toggle_btn.pack(side="left", padx=(8, 4))
        self.mjpg_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(toolbar, text="MJPG", variable=self.mjpg_var).pack(side="left", padx=4)
        self.lowlat_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(toolbar, text="LowLat", variable=self.lowlat_var).pack(side="left")
        ttk.Button(toolbar, text="▶️ Start", command=self.start).pack(side="left", padx=6)
        ttk.Button(toolbar, text="⏹️ Stop", command=self.stop).pack(side="left", padx=2)
        ttk.Checkbutton(toolbar, text="OpenCV Preview", variable=self.cv_preview).pack(side="left", padx=8)
        ttk.Checkbutton(toolbar, text="Eval Mode", variable=self.eval_mode).pack(side="right", padx=4)
        self.status_lbl = ttk.Label(toolbar, text="")
        self.status_lbl.pack(side="right", padx=4)

        # Confidence threshold slider row
        thresh_row = ttk.Frame(self.root)
        thresh_row.pack(fill="x", padx=12, pady=(0, 4))
        ttk.Label(thresh_row, text="Word Sensitivity:").pack(side="left")
        self._thresh_var = tk.DoubleVar(value=self._word_commit_thresh)
        thresh_slider = ttk.Scale(thresh_row, from_=1.0, to=8.0, orient="horizontal",
                                  variable=self._thresh_var, length=160,
                                  command=lambda v: setattr(self, '_word_commit_thresh', float(v)))
        thresh_slider.pack(side="left", padx=6)
        ttk.Label(thresh_row, text="(lower = easier trigger)", foreground="gray").pack(side="left")

        commands = ttk.Frame(self.root)
        commands.pack(fill="x", padx=12, pady=(0, 12))
        self._add_command_buttons(commands)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_close(self):
        self.stop()
        try:
            self.tts.stop()
        except Exception:
            pass
        self.root.destroy()

    def start(self):
        if self.running:
            self.stop()
        try:
            self.cam_index = int(self.cam_var.get())
        except Exception:
            self.cam_index = 0

        backend = None
        if os.name == "nt":
            bsel = (self.backend_var.get() or "DirectShow").lower()
            if bsel == "directshow":
                backend = cv2.CAP_DSHOW
            elif bsel == "msmf":
                backend = cv2.CAP_MSMF

        try:
            self.cap = cv2.VideoCapture(self.cam_index, backend) if backend else cv2.VideoCapture(self.cam_index)
        except Exception:
            self.cap = cv2.VideoCapture(self.cam_index)

        try:
            rw, rh = (self.res_var.get() or "640x480").split("x")
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(rw))
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(rh))
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            if self.lowlat_var.get() and hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if self.mjpg_var.get():
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        except Exception:
            pass

        if not self.cap or not self.cap.isOpened():
            messagebox.showerror("Camera", "Unable to open camera.")
            return

        self.smoother.clear()
        self.preview_image_id = None
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        if self.cv_preview.get():
            try:
                cv2.destroyWindow(self.cv_window_name)
            except Exception:
                pass
        if self.thread and self.thread.is_alive():
            try:
                self.thread.join(timeout=0.5)
            except Exception:
                pass
        try:
            self.preview.delete("all")
        except Exception:
            pass
        self.preview_image_id = None
        self.smoother.clear()

    def _on_preview_resize(self, event):
        if not self.resize_pending:
            self.resize_pending = True
            def apply():
                self.preview_target_w = max(100, self.preview.winfo_width())
                self.preview_target_h = max(80, self.preview.winfo_height())
                self.resize_pending = False
            self.root.after(150, apply)

    def _update_preview(self, photo, cx, cy):
        if not self.running:
            return
        try:
            if self.preview_image_id is None:
                self.preview_image_id = self.preview.create_image(cx, cy, image=photo)
            else:
                self.preview.coords(self.preview_image_id, cx, cy)
                self.preview.itemconfig(self.preview_image_id, image=photo)
        except Exception:
            pass

    def _run_on_ui(self, fn, *args):
        try:
            self.root.after(0, fn, *args)
        except Exception:
            pass

    def _set_output_text(self, text: str):
        self._run_on_ui(self.output_text.set, text)

    def _set_detected_text(self, text: str):
        self._run_on_ui(self.detected_text.set, text)

    def _mode_label(self, mode: str) -> str:
        return "Words Mode" if mode == "words" else "Alphabet Mode"

    def _format_detected_text(self, label, mode: str, accepted: bool = False) -> str:
        if label:
            suffix = " ✓" if accepted else ""
            return f"Detected: {label}{suffix} ({self._mode_label(mode)})"
        return f"Detected: — ({self._mode_label(mode)})"

    def _update_output_display(self):
        text = self.final_output
        if self.current_word:
            text = f"{text} {self.current_word}" if text else self.current_word
        self._set_output_text(text)

    def _on_space(self, event=None):
        self._finalize_word()
        return "break"

    def _on_enter(self, event=None):
        self.on_speak()
        return "break"

    def _on_backspace(self, event=None):
        if self.current_word:
            self.current_word = self.current_word[:-1]
            self._update_output_display()
        return "break"

    def _on_ctrl_backspace(self, event=None):
        self.current_word = ""
        self._update_output_display()
        return "break"

    def _on_clear_key(self, event=None):
        self.on_clear()
        return "break"

    def _on_mode_toggle(self):
        self.set_mode("alphabet" if self.active_mode == "words" else "words")

    def set_mode(self, mode: str):
        if mode not in ("alphabet", "words"):
            return
        if self._model_loading:
            return

        self._model_loading = True
        self.status_lbl.configure(text="Loading model…")
        self.mode_toggle_btn.configure(state="disabled")

        def _load():
            try:
                if mode == "alphabet":
                    model, classes, colors = self.load_alphabet_model()
                else:
                    model, classes, colors = self.load_words_model()

                with self._model_lock:
                    self.active_mode = mode
                    self.active_model = model
                    self.active_classes = classes
                    self.active_colors = colors
                    self.model = model
                    self.CLASSES = classes
                    self.COLORS = colors

                self.smoother.clear()
                self.current_word = ""
                self.last_commit_letter = None
                self.last_commit_ts = 0.0
                self.last_accept_ts = None
                self.last_seen_label = None
                self.streak = 0
                self.stable_since = 0.0
                self.last_none_ts = None
                self.rearm_ready = False
                self._word_scores.clear()
                self._word_commit_ts.clear()
                self._update_output_display()
                self._set_detected_text(self._format_detected_text(None, mode))
            finally:
                self._model_loading = False
                label = "Mode: Words" if mode == "words" else "Mode: Alphabet"
                self._run_on_ui(self.mode_var.set, mode == "words")
                self._run_on_ui(self.mode_toggle_btn.configure, text=label, state="normal")
                self._run_on_ui(self.status_lbl.configure, text="")

        threading.Thread(target=_load, daemon=True).start()

    def _loop(self):
        while self.running and self.cap and self.cap.isOpened():
            ok, frame = self.cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)

            with self._model_lock:
                model = self.active_model
                classes_ref = self.active_classes or []
                colors_ref = self.active_colors or []
                mode = self.active_mode

            if model is None:
                time.sleep(0.01)
                continue

            # Inference
            stable_label = None
            try:
                device = next(model.parameters()).device
                transformed = self.transforms(image=frame)
                inp = torch.unsqueeze(transformed['image'], dim=0).to(device)
                with torch.no_grad():
                    result = model(inp)
                probs = result['pred_logits'].softmax(-1)[:, :, :-1]
                max_probs, max_classes = probs.max(-1)
                # Use a lower confidence floor for bounding-box drawing in
                # words mode so the user sees the box even at medium confidence.
                draw_thresh = 0.3 if mode == "words" else 0.5
                keep = max_probs > draw_thresh
                bi, qi = torch.where(keep)
                if len(qi) > 0:
                    top = max_probs[bi, qi].argmax()
                    bi, qi = bi[top:top+1], qi[top:top+1]
                h, w = frame.shape[:2]
                bboxes = rescale_bboxes(result['pred_boxes'][bi, qi, :], (w, h))
                classes = max_classes[bi, qi]
                probas = max_probs[bi, qi]

                for bc, bp, bb in zip(classes, probas, bboxes):
                    idx = int(bc.detach().numpy())
                    color = colors_ref[idx] if idx < len(colors_ref) else (0, 255, 0)
                    x1, y1, x2, y2 = map(int, bb.detach().numpy())
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                    label = classes_ref[idx] if idx < len(classes_ref) else ""
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (x1, y1 - th - 10), (x1 + tw + 10, y1), color, -1)
                    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
                    cv2.putText(frame, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    if mode == "alphabet":
                        stable_label, _ = self.smoother.update(label, float(bp.detach().numpy()))

                now_ts = time.time()

                # ── Alphabet mode: streak-based commit ───────────────────────
                if mode == "alphabet":
                    valid_label = stable_label if (stable_label and len(stable_label) == 1 and stable_label in "ABCDEFGHIJKLMNOPQRSTUVWXYZ") else None

                    if valid_label is None:
                        if self.last_none_ts is None:
                            self.last_none_ts = now_ts
                        if (now_ts - self.last_none_ts) >= self.no_det_gap:
                            self.rearm_ready = True
                            self.last_seen_label = None
                            self.streak = 0
                            self.stable_since = now_ts
                        self._set_detected_text(self._format_detected_text(None, mode))
                    else:
                        if self.last_commit_letter and valid_label != self.last_commit_letter:
                            self.rearm_ready = True
                        if valid_label == self.last_seen_label:
                            self.streak += 1
                        else:
                            self.last_seen_label = valid_label
                            self.streak = 1
                            self.stable_since = now_ts
                            self.last_none_ts = None
                        stable_ok = (self.streak >= self.min_streak) or ((now_ts - self.stable_since) * 1000.0 >= self.min_stable_ms)
                        self._set_detected_text(self._format_detected_text(valid_label, mode, accepted=stable_ok))
                        if stable_ok:
                            self.last_accept_ts = now_ts
                            can_commit = False
                            if valid_label != self.last_commit_letter:
                                can_commit = True
                            elif (now_ts - self.last_commit_ts) >= self.repeat_gap and (self.rearm_ready or (now_ts - self.last_commit_ts) >= self.repeat_cooldown):
                                can_commit = True
                            if can_commit:
                                self.current_word += valid_label
                                self.last_commit_letter = valid_label
                                self.last_commit_ts = now_ts
                                self.rearm_ready = False
                                self._update_output_display()

                    if self.current_word and self.last_accept_ts and (now_ts - self.last_accept_ts) >= self.idle_timeout:
                        self._finalize_word()
                        self.last_accept_ts = None

                # ── Words mode: decaying confidence accumulator ───────────────
                else:
                    # Take the best prediction across ALL queries (not just > draw_thresh)
                    # so we accumulate evidence even at lower confidence.
                    raw_val, raw_qi = max_probs[0].max(0)
                    raw_conf = float(raw_val.detach())
                    raw_idx = int(max_classes[0, raw_qi])
                    raw_label = (
                        classes_ref[raw_idx]
                        if raw_conf >= self._word_min_conf and raw_idx < len(classes_ref)
                        else None
                    )

                    # Decay all buckets each frame so stale evidence fades away.
                    for k in list(self._word_scores.keys()):
                        self._word_scores[k] *= self._word_decay
                        if self._word_scores[k] < 0.05:
                            del self._word_scores[k]

                    # Accumulate evidence for this frame's best guess.
                    if raw_label:
                        self._word_scores[raw_label] = self._word_scores.get(raw_label, 0.0) + raw_conf

                    # Find the leading candidate.
                    if self._word_scores:
                        best_word = max(self._word_scores, key=lambda k: self._word_scores[k])
                        best_score = self._word_scores[best_word]
                    else:
                        best_word, best_score = None, 0.0

                    # Show live feedback with a progress percentage.
                    if best_word and best_score > 0.3:
                        pct = int(min(100, best_score / self._word_commit_thresh * 100))
                        mark = "\u2713" if best_score >= self._word_commit_thresh else "\u2026"
                        self._set_detected_text(f"Detected: {best_word} [{pct}%] {mark} (Words Mode)")
                        self._run_on_ui(self.word_progress.configure, value=pct)
                    else:
                        self._set_detected_text("Detected: \u2014 (Words Mode)")
                        self._run_on_ui(self.word_progress.configure, value=0)

                    # Commit once the accumulated score crosses the threshold.
                    if best_word and best_score >= self._word_commit_thresh:
                        last_commit = self._word_commit_ts.get(best_word, 0.0)
                        if (now_ts - last_commit) >= self._word_cooldown:
                            self._word_commit_ts[best_word] = now_ts
                            self._word_scores[best_word] = 0.0
                            self._append_output(best_word)
                            self._run_on_ui(self._append_history, best_word)
            except Exception as e:
                self._set_detected_text(f"Error: {e}")

            # Render
            now = time.time()
            try:
                if self.cv_preview.get():
                    cv2.imshow(self.cv_window_name, frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                    try:
                        if cv2.getWindowProperty(self.cv_window_name, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    except cv2.error:
                        break
                else:
                    if (now - self._last_render_ts) >= self.render_interval:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img = Image.fromarray(rgb)
                        tw, th = self.preview_target_w, self.preview_target_h
                        fh, fw = frame.shape[:2]
                        scale = min(tw / fw, th / fh)
                        nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))
                        resample = getattr(Image, "Resampling", Image).LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
                        img = img.resize((nw, nh), resample)
                        self.photo = ImageTk.PhotoImage(img)
                        self._photo_cache.append(self.photo)
                        if len(self._photo_cache) > 3:
                            self._photo_cache.pop(0)
                        cx = self.preview.winfo_width() // 2
                        cy = self.preview.winfo_height() // 2
                        self.root.after(0, self._update_preview, self.photo, cx, cy)
                        self._last_render_ts = now

                self._fps_frames += 1
                if (now - self._fps_ts) >= 1.0:
                    self._fps_value = self._fps_frames / (now - self._fps_ts)
                    self._fps_ts = now
                    self._fps_frames = 0
                    if self.eval_mode.get():
                        self.status_lbl.configure(text=f"FPS: {self._fps_value:.1f}")
            except Exception:
                pass

            time.sleep(0.005)

    def _append_output(self, token):
        txt = self.final_output.strip()
        self.final_output = f"{txt} {token}" if txt else token
        self._update_output_display()
        # Auto-speak: fire TTS after a pause when auto-speak is enabled
        self._last_auto_speak_ts = time.time()
        if self.auto_speak.get():
            def _delayed_speak(expected_ts):
                if self._last_auto_speak_ts == expected_ts:
                    self.tts.speak(self.final_output)
            ts = self._last_auto_speak_ts
            self.root.after(int(self._auto_speak_idle * 1000), _delayed_speak, ts)

    def _finalize_word(self):
        if not self.current_word:
            return
        word = self.current_word
        self.current_word = ""
        self._append_output(word)
        self._run_on_ui(self._append_history, word)

    def _append_history(self, token):
        chip = ttk.Label(self.history_inner, text=token, relief="groove", padding=(8, 4))
        chip.pack(side="left", padx=4)
        self.history_chips.append(chip)
        while len(self.history_chips) > MAX_HISTORY_CHIPS:
            self.history_chips.pop(0).destroy()
        self.history_canvas.xview_moveto(1.0)

    def on_clear(self):
        self.final_output = ""
        self.current_word = ""
        self.last_commit_letter = None
        self.last_commit_ts = 0.0
        self.last_accept_ts = None
        self.last_seen_label = None
        self.streak = 0
        self.stable_since = 0.0
        self.last_none_ts = None
        self.rearm_ready = False
        self._word_scores.clear()
        self._word_commit_ts.clear()
        self.output_text.set("")
        self.detected_text.set(self._format_detected_text(None, self.active_mode))
        for chip in self.history_chips:
            chip.destroy()
        self.history_chips.clear()
        self.history_canvas.delete("all")
        self.history_inner = ttk.Frame(self.history_canvas)
        self.history_canvas.create_window((0, 0), window=self.history_inner, anchor="nw")
        self.history_inner.bind("<Configure>", lambda e: self.history_canvas.configure(scrollregion=self.history_canvas.bbox("all")))
        for chip in self.playback_chips:
            chip.destroy()
        self.playback_chips.clear()
        self.playback_canvas.delete("all")
        self.playback_inner = ttk.Frame(self.playback_canvas)
        self.playback_canvas.create_window((0, 0), window=self.playback_inner, anchor="nw")
        self.playback_inner.bind("<Configure>", lambda e: self.playback_canvas.configure(scrollregion=self.playback_canvas.bbox("all")))
        self.smoother.clear()

    def on_save(self):
        import datetime
        text = self.final_output.strip()
        if not text:
            messagebox.showinfo("Save", "Nothing to save yet.")
            return
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = PROJECT_ROOT / f"transcript_{ts}.txt"
        try:
            save_path.write_text(text, encoding="utf-8")
            messagebox.showinfo("Saved", f"Transcript saved to:\n{save_path}")
        except Exception as e:
            messagebox.showerror("Save", f"Failed to save: {e}")

    def on_speak(self):
        try:
            text = self.current_word if self.current_word else self.final_output
            self.tts.speak(text)
        except Exception as e:
            messagebox.showerror("Speak", f"TTS failed: {e}")

    def on_voice(self):
        text = self.input_text.get().strip()
        if text:
            try:
                self.tts.speak(text)
            except Exception as e:
                messagebox.showerror("Voice", f"TTS failed: {e}")

    def on_show_signs(self):
        text = self.input_text.get().strip()
        seq = text_to_sequence(text)
        for chip in self.playback_chips:
            chip.destroy()
        self.playback_chips.clear()
        for kind, token in seq:
            chip = ttk.Label(self.playback_inner, text=token, relief="groove", padding=(8, 4))
            chip.pack(side="left", padx=4)
            self.playback_chips.append(chip)
        self.playback_canvas.xview_moveto(1.0)

    def _python_for_mode(self):
        return VENV_PYTHONW if HIDE_CONSOLE and VENV_PYTHONW.exists() else VENV_PYTHON

    def _run_command(self, args):
        try:
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" and HIDE_CONSOLE else 0
            subprocess.Popen(args, cwd=PROJECT_ROOT, creationflags=flags)
        except Exception as e:
            messagebox.showerror("Command", f"Failed: {e}")

    def _add_command_buttons(self, parent):
        py = self._python_for_mode()
        row = ttk.Frame(parent)
        row.pack(fill="x")
        ttk.Button(row, text="📥 Collect", command=lambda: self._run_command([str(py), str(PROJECT_ROOT / 'src' / 'utils' / 'collect_images.py')])).pack(side="left", padx=2, pady=2)
        ttk.Button(row, text="🛠️ Train", command=lambda: self._run_command([str(py), str(PROJECT_ROOT / 'src' / 'train.py')])).pack(side="left", padx=2, pady=2)
        ttk.Button(row, text="🧪 Test", command=lambda: self._run_command([str(py), str(PROJECT_ROOT / 'src' / 'test.py')])).pack(side="left", padx=2, pady=2)
        ttk.Button(row, text="⚡ Realtime", command=lambda: self._run_command([str(py), str(PROJECT_ROOT / 'src' / 'realtime.py')])).pack(side="left", padx=2, pady=2)
        ttk.Button(row, text="🗂 Data", command=lambda: self._run_command([str(py), str(PROJECT_ROOT / 'src' / 'data.py')])).pack(side="left", padx=2, pady=2)
        lblstudio = PROJECT_ROOT / '.venv' / 'Scripts' / 'label-studio.exe'
        ttk.Button(row, text="🏷️ Label Studio", command=lambda: self._run_command([str(lblstudio)])).pack(side="left", padx=2, pady=2)

    def _load_classes_from_meta(self, ckpt_rel, fallback):
        ckpt_path = Path(resource_path(ckpt_rel))
        meta_path = ckpt_path.with_name("meta.json")
        if meta_path.exists():
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                classes = meta.get("classes")
                if isinstance(classes, list) and classes:
                    return classes
            except Exception:
                pass
        return fallback

    def load_alphabet_model(self):
        if self._alphabet_model is not None and self._alphabet_classes is not None and self._alphabet_colors is not None:
            return self._alphabet_model, self._alphabet_classes, self._alphabet_colors

        fallback_classes = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        classes = self._load_classes_from_meta(ALPHABET_CKPT, fallback_classes)
        model = DETR(num_classes=len(classes))
        model.eval()
        ckpt_path = resource_path(ALPHABET_CKPT)
        try:
            model.load_pretrained(ckpt_path)
        except Exception as e:
            messagebox.showerror("Model", f"Failed to load model at {ckpt_path}:\n{e}")

        colors = self._resolve_colors(classes)
        self._alphabet_model = model
        self._alphabet_classes = classes
        self._alphabet_colors = colors
        return model, classes, colors

    def load_words_model(self):
        if self._words_model is not None and self._words_classes is not None and self._words_colors is not None:
            return self._words_model, self._words_classes, self._words_colors

        classes = self._load_classes_from_meta(WORDS_CKPT, WORD_CLASSES)
        model = DETR(num_classes=len(classes))
        model.eval()
        ckpt_path = resource_path(WORDS_CKPT)
        try:
            model.load_pretrained(ckpt_path)
        except Exception as e:
            messagebox.showerror("Model", f"Failed to load model at {ckpt_path}:\n{e}")

        colors = self._resolve_colors(classes)
        self._words_model = model
        self._words_classes = classes
        self._words_colors = colors
        return model, classes, colors

    def _resolve_colors(self, classes):
        colors = get_colors()
        if isinstance(colors, list) and len(colors) >= len(classes):
            return colors[:len(classes)]

        palette = []
        for i in range(len(classes)):
            r = int((37 * i) % 255)
            g = int((83 * i) % 255)
            b = int((149 * i) % 255)
            palette.append((r, g, b))
        return palette


def main():
    root = tk.Tk()
    SignBridgeApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
