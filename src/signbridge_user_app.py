import os
import sys
import time
import threading
from typing import Optional
from pathlib import Path

# Force CPU-only before importing torch
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import cv2
import torch
import albumentations as A

try:
    from albumentations.pytorch import ToTensorV2 as A_ToTensorV2
except Exception:
    A_ToTensorV2 = getattr(A, "ToTensorV2")

from PIL import Image, ImageTk

from model import DETR
from utils.setup import get_classes, get_colors
from utils.boxes import rescale_bboxes
from core.smoothing import SmoothingBuffer
from core.playback import text_to_sequence
from services.tts import TTSWorker

import tkinter as tk
from tkinter import ttk, messagebox

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_ICON = PROJECT_ROOT / "assets" / "icon.ico"

PREVIEW_W = 520
PREVIEW_H = 300
MAX_HISTORY_CHIPS = 30


def resource_path(relative_path: str) -> str:
    base = getattr(sys, "_MEIPASS", None) or PROJECT_ROOT
    return str(Path(base, relative_path))


class LetterAggregator:
    VALID = set("ABCDEFGHIJKLMNOPQRS")

    def __init__(
        self,
        min_streak: int = 6,
        min_stable_ms: int = 350,
        repeat_gap: float = 0.35,
        rearm_gap: float = 0.20,
        idle_timeout: float = 1.0,
    ):
        self.min_streak = min_streak
        self.min_stable_ms = min_stable_ms
        self.repeat_gap = repeat_gap
        self.rearm_gap = rearm_gap
        self.idle_timeout = idle_timeout
        self.reset()

    def reset(self):
        self.last_seen_label: Optional[str] = None
        self.streak = 0
        self.stable_since = 0.0
        self.last_none_ts: Optional[float] = None
        self.rearm_ready = False

        self.last_commit_letter: Optional[str] = None
        self.last_commit_ts = 0.0
        self.last_accept_ts: Optional[float] = None
        self.idle_fired = False

    def update(
        self,
        label: Optional[str],
        confidence: Optional[float],
        ts: float,
        manual_commit: bool = False,
        manual_finalize: bool = False,
    ):
        commit_letter = None
        finalize_word = False
        stable_label = None
        stable_ok = False

        if manual_finalize:
            finalize_word = True

        valid_label = label if (label and len(label) == 1 and label in self.VALID) else None

        if valid_label is None:
            if self.last_none_ts is None:
                self.last_none_ts = ts
            if (ts - self.last_none_ts) >= self.rearm_gap:
                self.rearm_ready = True
            self.last_seen_label = None
            self.streak = 0
            self.stable_since = ts
        else:
            if self.last_commit_letter and valid_label != self.last_commit_letter:
                self.rearm_ready = True

            if valid_label == self.last_seen_label:
                self.streak += 1
            else:
                self.last_seen_label = valid_label
                self.streak = 1
                self.stable_since = ts
                self.last_none_ts = None

            stable_ok = (self.streak >= self.min_streak) or (
                (ts - self.stable_since) * 1000.0 >= self.min_stable_ms
            )

            if stable_ok:
                stable_label = valid_label
                if valid_label != self.last_commit_letter:
                    commit_letter = valid_label
                else:
                    if (ts - self.last_commit_ts) >= self.repeat_gap and (self.rearm_ready or manual_commit):
                        commit_letter = valid_label

                if commit_letter:
                    self.last_commit_letter = commit_letter
                    self.last_commit_ts = ts
                    self.last_accept_ts = ts
                    self.idle_fired = False
                    self.rearm_ready = False

        if self.last_accept_ts is not None and not self.idle_fired:
            if (ts - self.last_accept_ts) >= self.idle_timeout:
                finalize_word = True
                self.idle_fired = True

        return commit_letter, finalize_word, stable_label, stable_ok


class SignBridgeUserApp:
    def __init__(self, root: tk.Tk, cam_index: int = 0):
        self.root = root
        self.cam_index = cam_index
        self.root.title("SignBridge")
        try:
            if ASSETS_ICON.exists():
                self.root.iconbitmap(default=str(ASSETS_ICON))
        except Exception:
            pass

        self.device = torch.device("cpu")
        torch.set_grad_enabled(False)

        self.running = False
        self.thread: threading.Thread | None = None
        self.cap = None

        self.preview_target_w = PREVIEW_W
        self.preview_target_h = PREVIEW_H
        self.resize_pending = False

        self.output_text = tk.StringVar(value="")
        self.detected_text = tk.StringVar(value="Detected: —")

        self.current_word: list[str] = []
        self.current_word_text = tk.StringVar(value="")
        self.last_finalized_text = tk.StringVar(value="")

        self.speak_cooldown = 1.2
        self._last_spoken_ts = 0.0
        self._last_spoken_word = ""

        self._manual_commit = False
        self._manual_finalize = False

        self.history_chips: list[ttk.Label] = []
        self.playback_chips: list[ttk.Label] = []

        self.render_interval = 1.0 / 30.0
        self._last_render_ts = 0.0

        self._fps_ts = time.time()
        self._fps_frames = 0
        self._fps_value = 0.0
        self.eval_mode = tk.BooleanVar(value=False)

        self.cv_preview = tk.BooleanVar(value=False)
        self.cv_window_name = "SignBridge Preview"

        self._photo_cache: list[ImageTk.PhotoImage] = []
        self._photo = None
        self._preview_image_id = None

        self.smoother = SmoothingBuffer(window=9, switch_votes=3, min_conf=0.5)
        self.tts = TTSWorker()
        self.tts.start()

        self.aggregator = LetterAggregator(
            min_streak=6,
            min_stable_ms=350,
            repeat_gap=0.35,
            rearm_gap=0.20,
            idle_timeout=1.0,
        )

        self.transforms = A.Compose([
            A.Resize(224, 224),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            A_ToTensorV2(),
        ])

        self.model = DETR(num_classes=19)
        self.model.to(self.device)
        self.model.eval()

        ckpt_path = resource_path("checkpoints/99_model.pt")
        try:
            self.model.load_pretrained(ckpt_path)
        except Exception as e:
            messagebox.showerror("Model", f"Failed to load model at {ckpt_path}:\n{e}")

        self.CLASSES = get_classes()
        self.COLORS = get_colors()

        self._build_ui()

        self.root.bind_all("<BackSpace>", self._on_backspace)
        self.root.bind_all("<Control-BackSpace>", self._on_ctrl_backspace)
        self.root.bind_all("<Return>", self._on_enter)
        self.root.bind_all("<space>", self._on_space)
        self.root.bind_all("<Shift-space>", self._on_shift_space)
        self.root.bind_all("<c>", self._on_clear_key)
        self.root.bind_all("<C>", self._on_clear_key)

    def _build_ui(self):
        paned = ttk.Panedwindow(self.root, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=12, pady=12)

        left = ttk.LabelFrame(paned, text="Sign Recognition")
        right = ttk.LabelFrame(paned, text="Output")
        paned.add(left, weight=1)
        paned.add(right, weight=1)

        self.preview = tk.Canvas(left, width=PREVIEW_W, height=PREVIEW_H, bg="#000000", highlightthickness=0)
        self.preview.pack(fill="both", expand=True, padx=8, pady=8)
        self.preview.bind("<Configure>", self._on_preview_resize)

        controls = ttk.Frame(left)
        controls.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Label(controls, textvariable=self.detected_text).pack(side="left")
        ttk.Button(controls, text="🔊 Speak", command=self.on_speak).pack(side="left", padx=(12, 6))
        ttk.Button(controls, text="🗑️ Clear", command=self.on_clear).pack(side="left", padx=6)

        status = ttk.Frame(left)
        status.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Label(status, text="Current word:").pack(side="left")
        ttk.Label(status, textvariable=self.current_word_text, font=("Segoe UI", 12, "bold")).pack(side="left", padx=(6, 16))
        ttk.Label(status, text="Last word:").pack(side="left")
        ttk.Label(status, textvariable=self.last_finalized_text, font=("Segoe UI", 12)).pack(side="left", padx=(6, 0))

        self.output_lbl = ttk.Label(right, textvariable=self.output_text, anchor="nw", wraplength=520, font=("Segoe UI", 16))
        self.output_lbl.pack(fill="both", expand=True, padx=8, pady=8)
        right.bind("<Configure>", lambda e: self.output_lbl.configure(wraplength=max(200, e.width - 16)))

        comms = ttk.LabelFrame(self.root, text="Hearing → Deaf")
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
        self.playback_inner.bind(
            "<Configure>",
            lambda e: self.playback_canvas.configure(scrollregion=self.playback_canvas.bbox("all")),
        )

        hist = ttk.LabelFrame(self.root, text="History")
        hist.pack(fill="x", padx=12, pady=(0, 12))
        self.history_canvas = tk.Canvas(hist, height=56, highlightthickness=0)
        self.history_canvas.pack(side="top", fill="x", expand=True, padx=8, pady=8)
        self.history_scroll = ttk.Scrollbar(hist, orient="horizontal", command=self.history_canvas.xview)
        self.history_scroll.pack(side="bottom", fill="x")
        self.history_canvas.configure(xscrollcommand=self.history_scroll.set)
        self.history_inner = ttk.Frame(self.history_canvas)
        self.history_canvas.create_window((0, 0), window=self.history_inner, anchor="nw")
        self.history_inner.bind(
            "<Configure>",
            lambda e: self.history_canvas.configure(scrollregion=self.history_canvas.bbox("all")),
        )

        toolbar = ttk.Frame(self.root)
        toolbar.pack(fill="x", padx=12, pady=(0, 12))

        ttk.Label(toolbar, text="Camera:").pack(side="left")
        self.cam_var = tk.StringVar(value=str(self.cam_index))
        ttk.Combobox(toolbar, textvariable=self.cam_var, values=["0", "1", "2", "3"], width=3, state="readonly").pack(
            side="left", padx=4
        )

        ttk.Label(toolbar, text="Backend:").pack(side="left", padx=(8, 2))
        self.backend_var = tk.StringVar(value="DirectShow")
        ttk.Combobox(toolbar, textvariable=self.backend_var, values=["Default", "DirectShow", "MSMF"], width=10, state="readonly").pack(
            side="left"
        )

        ttk.Label(toolbar, text="Res:").pack(side="left", padx=(8, 2))
        self.res_var = tk.StringVar(value="640x480")
        ttk.Combobox(toolbar, textvariable=self.res_var, values=["640x480", "1280x720"], width=9, state="readonly").pack(
            side="left"
        )

        self.mjpg_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(toolbar, text="MJPG", variable=self.mjpg_var).pack(side="left", padx=4)

        self.lowlat_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(toolbar, text="LowLat", variable=self.lowlat_var).pack(side="left")

        ttk.Button(toolbar, text="▶️ Start", command=self.start).pack(side="left", padx=6)
        ttk.Button(toolbar, text="⏹️ Stop", command=self.stop).pack(side="left", padx=2)

        ttk.Checkbutton(toolbar, text="OpenCV Preview", variable=self.cv_preview).pack(side="left", padx=8)
        ttk.Checkbutton(toolbar, text="Eval", variable=self.eval_mode).pack(side="right", padx=4)

        self.status_lbl = ttk.Label(toolbar, text="")
        self.status_lbl.pack(side="right", padx=4)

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
        self._preview_image_id = None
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

        try:
            if self.cv_preview.get():
                cv2.destroyWindow(self.cv_window_name)
        except Exception:
            pass

        if self.thread and self.thread.is_alive():
            try:
                self.thread.join(timeout=0.75)
            except Exception:
                pass

        try:
            self.preview.delete("all")
        except Exception:
            pass

        self._preview_image_id = None
        try:
            self.smoother.clear()
        except Exception:
            pass

    def _on_preview_resize(self, event):
        if self.resize_pending:
            return
        self.resize_pending = True

        def apply():
            try:
                self.preview_target_w = max(100, self.preview.winfo_width())
                self.preview_target_h = max(80, self.preview.winfo_height())
            finally:
                self.resize_pending = False

        self.root.after(150, apply)

    def _update_preview(self, photo: ImageTk.PhotoImage, cx: int, cy: int):
        if not self.running:
            return
        try:
            if self._preview_image_id is None:
                self._preview_image_id = self.preview.create_image(cx, cy, image=photo)
            else:
                self.preview.coords(self._preview_image_id, cx, cy)
                self.preview.itemconfig(self._preview_image_id, image=photo)
        except Exception:
            pass

    def _on_backspace(self, event=None):
        if self.current_word:
            self.current_word.pop()
            self.current_word_text.set("".join(self.current_word))
        return "break"

    def _on_ctrl_backspace(self, event=None):
        self.current_word.clear()
        self.current_word_text.set("")
        return "break"

    def _on_enter(self, event=None):
        self._speak_current_or_output()
        return "break"

    def _on_space(self, event=None):
        self._manual_finalize = True
        return "break"

    def _on_shift_space(self, event=None):
        self._manual_commit = True
        return "break"

    def _on_clear_key(self, event=None):
        self.on_clear()
        return "break"

    def _commit_letter(self, letter: str):
        self.current_word.append(letter)
        self.current_word_text.set("".join(self.current_word))

    def _finalize_word(self):
        if not self.current_word:
            return
        word = "".join(self.current_word)
        self.current_word.clear()
        self.current_word_text.set("")
        self.last_finalized_text.set(word)

        self._append_history(word)
        self._append_output(word)

    def _speak_current_or_output(self):
        now = time.time()
        word = "".join(self.current_word).strip()
        text = word if word else self.output_text.get().strip()

        if not text:
            return

        if text == self._last_spoken_word and (now - self._last_spoken_ts) < self.speak_cooldown:
            return

        self._last_spoken_word = text
        self._last_spoken_ts = now
        self.tts.speak(text)

    def _loop(self):
        while self.running and self.cap and self.cap.isOpened():
            ok, frame = self.cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)

            # Inference
            stable_label = None
            stable_conf = None
            detected_any = False
            try:
                transformed = self.transforms(image=frame)
                img_tensor = torch.unsqueeze(transformed["image"], dim=0).to(self.device)

                result = self.model(img_tensor)
                probs = result["pred_logits"].softmax(-1)[:, :, :-1]
                max_probs, max_classes = probs.max(-1)

                keep = max_probs > 0.5
                bi, qi = torch.where(keep)
                if len(qi) > 0:
                    top = max_probs[bi, qi].argmax()
                    bi, qi = bi[top : top + 1], qi[top : top + 1]

                h, w = frame.shape[:2]
                bboxes = rescale_bboxes(result["pred_boxes"][bi, qi, :], (w, h))
                classes = max_classes[bi, qi]
                probas = max_probs[bi, qi]

                for bc, bp, bb in zip(classes, probas, bboxes):
                    detected_any = True
                    idx = int(bc.detach().cpu().numpy())
                    color = self.COLORS[idx]

                    x1, y1, x2, y2 = map(int, bb.detach().cpu().numpy())
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

                    label = self.CLASSES[idx]
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (x1, y1 - th - 10), (x1 + tw + 10, y1), color, -1)
                    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
                    cv2.putText(frame, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

                    stable_label, stable_conf = self.smoother.update(label, float(bp.detach().cpu().numpy()))

                if not detected_any:
                    stable_label = None
                    stable_conf = None

                now_ts = time.time()
                commit, finalize, stable_label, stable_ok = self.aggregator.update(
                    stable_label,
                    stable_conf,
                    now_ts,
                    manual_commit=self._manual_commit,
                    manual_finalize=self._manual_finalize,
                )
                self._manual_commit = False
                self._manual_finalize = False

                if stable_ok and stable_label:
                    self.detected_text.set(f"Detected: {stable_label} ✓")
                else:
                    self.detected_text.set("Detected: —")

                if commit:
                    self._commit_letter(commit)

                if finalize:
                    self._finalize_word()

            except Exception as e:
                self.detected_text.set(f"Error: {e}")

            # Render
            now = time.time()
            try:
                if self.cv_preview.get():
                    cv2.imshow(self.cv_window_name, frame)
                    try:
                        if cv2.getWindowProperty(self.cv_window_name, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    except cv2.error:
                        break
                    _ = cv2.waitKey(1) & 0xFF
                else:
                    if (now - self._last_render_ts) < self.render_interval:
                        time.sleep(0.004)
                        continue

                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(rgb)

                    tw, th = self.preview_target_w, self.preview_target_h
                    fh, fw = frame.shape[:2]
                    scale = min(tw / fw, th / fh)
                    nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))

                    resample = getattr(Image, "Resampling", None)
                    resample = resample.LANCZOS if resample else Image.LANCZOS
                    img = img.resize((nw, nh), resample)

                    self._photo = ImageTk.PhotoImage(img)
                    self._photo_cache.append(self._photo)
                    if len(self._photo_cache) > 3:
                        self._photo_cache.pop(0)

                    cx = self.preview.winfo_width() // 2
                    cy = self.preview.winfo_height() // 2
                    self.root.after(0, self._update_preview, self._photo, cx, cy)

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

        self.running = False

    def _append_output(self, token: str):
        txt = self.output_text.get().strip()
        self.output_text.set(f"{txt} {token}" if txt else token)

    def _append_history(self, token: str):
        chip = ttk.Label(self.history_inner, text=token, relief="groove", padding=(8, 4))
        chip.pack(side="left", padx=4)
        self.history_chips.append(chip)

        while len(self.history_chips) > MAX_HISTORY_CHIPS:
            old = self.history_chips.pop(0)
            try:
                old.destroy()
            except Exception:
                pass

        try:
            self.history_canvas.xview_moveto(1.0)
        except Exception:
            pass

    def on_clear(self):
        self.current_word.clear()
        self.current_word_text.set("")
        self.last_finalized_text.set("")
        self.output_text.set("")
        self.detected_text.set("Detected: —")

        for chip in self.history_chips:
            try:
                chip.destroy()
            except Exception:
                pass
        self.history_chips.clear()

        try:
            self.history_canvas.delete("all")
            self.history_inner = ttk.Frame(self.history_canvas)
            self.history_canvas.create_window((0, 0), window=self.history_inner, anchor="nw")
            self.history_inner.bind(
                "<Configure>",
                lambda e: self.history_canvas.configure(scrollregion=self.history_canvas.bbox("all")),
            )
        except Exception:
            pass

        for chip in self.playback_chips:
            try:
                chip.destroy()
            except Exception:
                pass
        self.playback_chips.clear()

        try:
            self.playback_canvas.delete("all")
            self.playback_inner = ttk.Frame(self.playback_canvas)
            self.playback_canvas.create_window((0, 0), window=self.playback_inner, anchor="nw")
            self.playback_inner.bind(
                "<Configure>",
                lambda e: self.playback_canvas.configure(scrollregion=self.playback_canvas.bbox("all")),
            )
        except Exception:
            pass

        try:
            self.smoother.clear()
        except Exception:
            pass

        try:
            self.aggregator.reset()
        except Exception:
            pass

    def on_speak(self):
        try:
            self._speak_current_or_output()
        except Exception as e:
            messagebox.showerror("Speak", f"Text-to-speech failed: {e}")

    def on_voice(self):
        text = self.input_text.get().strip()
        if not text:
            return
        try:
            self.tts.speak(text)
        except Exception as e:
            messagebox.showerror("Voice", f"Text-to-speech failed: {e}")

    def on_show_signs(self):
        text = self.input_text.get().strip()
        seq = text_to_sequence(text)

        for chip in self.playback_chips:
            try:
                chip.destroy()
            except Exception:
                pass
        self.playback_chips.clear()

        for kind, token in seq:
            disp = token
            chip = ttk.Label(self.playback_inner, text=disp, relief="groove", padding=(8, 4))
            chip.pack(side="left", padx=4)
            self.playback_chips.append(chip)

        try:
            self.playback_canvas.xview_moveto(1.0)
        except Exception:
            pass


def main():
    root = tk.Tk()
    SignBridgeUserApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
