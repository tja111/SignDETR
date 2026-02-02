import subprocess
import sys
import os
import time
import threading
from pathlib import Path
import tkinter as tk
from tkinter import messagebox

# Resolve project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
VENV_PYTHONW = PROJECT_ROOT / ".venv" / "Scripts" / "pythonw.exe"
LABEL_STUDIO_EXE = PROJECT_ROOT / ".venv" / "Scripts" / "label-studio.exe"
ASSETS_ICON = PROJECT_ROOT / "assets" / "icon.ico"  # optional window icon if present

# Default behavior: hide terminals for launched commands
HIDE_CONSOLE = True

SCRIPTS = {
    "📥 Collect Pictures": PROJECT_ROOT / "src" / "utils" / "collect_images.py",
    "🛠️ Train (images for testing)": PROJECT_ROOT / "src" / "train.py",
    "🧪 Test (images for realtime)": PROJECT_ROOT / "src" / "test.py",
    "⚡ Realtime (see if working)": PROJECT_ROOT / "src" / "realtime.py",
    "🗂 Data Utilities": PROJECT_ROOT / "src" / "data.py",
}


def _python_for_mode():
    """Prefer pythonw.exe when hiding console; fallback to python.exe."""
    if HIDE_CONSOLE and VENV_PYTHONW.exists():
        return VENV_PYTHONW
    return VENV_PYTHON


def run_command(args):
    """Run a command in project root; hide or show terminal based on HIDE_CONSOLE."""
    try:
        creationflags = 0
        if os.name == "nt":
            if HIDE_CONSOLE:
                creationflags = subprocess.CREATE_NO_WINDOW
            else:
                creationflags = subprocess.CREATE_NEW_CONSOLE

        proc = subprocess.Popen(
            args,
            cwd=PROJECT_ROOT,
            creationflags=creationflags,
        )
        return proc
    except FileNotFoundError as e:
        messagebox.showerror("Error", f"File not found: {e}")
    except Exception as e:
        messagebox.showerror("Error", f"Failed to start command:\n{e}")


def ensure_paths():
    errors = []
    if not VENV_PYTHON.exists():
        errors.append(f"Missing venv Python: {VENV_PYTHON}")
    for name, script in SCRIPTS.items():
        if not script.exists():
            errors.append(f"Missing script: {script} ({name})")
    if errors:
        messagebox.showerror("Setup Issue", "\n".join(errors))
        return False
    return True


def on_run_script(script_path: Path, title: str):
    if not ensure_paths():
        return
    py = _python_for_mode()
    args = [str(py), str(script_path)]
    run_command(args)


def on_label_studio():
    if not LABEL_STUDIO_EXE.exists():
        messagebox.showerror("Label Studio", f"Not found: {LABEL_STUDIO_EXE}\nInstall it in your venv.")
        return
    run_command([str(LABEL_STUDIO_EXE)])


class CameraPanel:
    """Embed camera preview with Start/Stop controls."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.frame = tk.LabelFrame(root, text="📷 Camera")
        self.frame.pack(fill="both", expand=True, padx=10, pady=10)

        self.preview = tk.Label(self.frame)
        self.preview.pack(fill="both", expand=True)

        controls = tk.Frame(self.frame)
        controls.pack(fill="x", pady=6)
        tk.Button(controls, text="Start Camera", command=self.start).pack(side="left", padx=4)
        tk.Button(controls, text="Stop Camera", command=self.stop).pack(side="left", padx=4)

        self.running = False
        self.thread: threading.Thread | None = None
        self.cap = None
        self._photo = None

        # Lazy imports to avoid hard dependency if cv2/Pillow missing
        self.cv2 = None
        self.Image = None
        self.ImageTk = None

    def _lazy_imports(self):
        if self.cv2 is None:
            try:
                import cv2  # type: ignore
                self.cv2 = cv2
            except Exception as e:
                messagebox.showerror("Camera", f"OpenCV not available: {e}\nInstall 'opencv-python' in your venv.")
                return False
        if self.Image is None or self.ImageTk is None:
            try:
                from PIL import Image, ImageTk  # type: ignore
                self.Image, self.ImageTk = Image, ImageTk
            except Exception:
                # Fallback: show info label if Pillow not present
                self.Image = None
                self.ImageTk = None
        return True

    def start(self, index: int = 0):
        if not self._lazy_imports():
            return
        if self.running:
            return
        self.cap = self.cv2.VideoCapture(index)
        if not self.cap or not self.cap.isOpened():
            messagebox.showerror("Camera", "Unable to open camera. Check device permissions and availability.")
            return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                break
            # Convert to RGB and show in Tkinter
            try:
                rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
                if self.Image is not None and self.ImageTk is not None:
                    img = self.Image.fromarray(rgb)
                    # Resize preview keeping aspect
                    w = self.preview.winfo_width() or 640
                    h = self.preview.winfo_height() or 480
                    img = img.resize((w, h))
                    self._photo = self.ImageTk.PhotoImage(img)
                    self.preview.configure(image=self._photo)
                else:
                    # Minimal fallback: show text if Pillow missing
                    self.preview.configure(text="Camera running (Pillow not installed for preview)")
            except Exception as e:
                print("Camera preview error:", e)
            time.sleep(0.01)

    def stop(self):
        self.running = False
        try:
            if self.cap:
                self.cap.release()
        except Exception:
            pass
        self.preview.configure(image="", text="")


def build_ui(root: tk.Tk) -> CameraPanel:
    root.title("SignDETR Launcher")
    root.geometry("680x520")
    try:
        if ASSETS_ICON.exists():
            root.iconbitmap(default=str(ASSETS_ICON))
    except Exception:
        pass

    info = tk.Label(root, text=f"Project: {PROJECT_ROOT}", anchor="w")
    info.pack(fill="x", padx=10, pady=(10, 6))

    btns = [
        ("📥 Collect Pictures", SCRIPTS["📥 Collect Pictures"]),
        ("🛠️ Train (images for testing)", SCRIPTS["🛠️ Train (images for testing)"]),
        ("🧪 Test (images for realtime)", SCRIPTS["🧪 Test (images for realtime)"]),
        ("⚡ Realtime (see if working)", SCRIPTS["⚡ Realtime (see if working)"]),
        ("🗂 Data Utilities", SCRIPTS["🗂 Data Utilities"]),
    ]

    grid = tk.Frame(root)
    grid.pack(fill="x", padx=10, pady=(4, 8))
    for i, (title, script) in enumerate(btns):
        tk.Button(grid, text=title, command=lambda s=script, t=title: on_run_script(s, t)).grid(
            row=0, column=i, padx=4, pady=4, sticky="ew"
        )
        grid.grid_columnconfigure(i, weight=1)

    tk.Button(root, text="🏷️ Open Label Studio", command=on_label_studio).pack(fill="x", padx=10, pady=(4, 8))

    cam = CameraPanel(root)

    footer = tk.Label(
        root,
        text=(
            "Terminals are hidden by default. Close the window or press 'Stop Camera' to end preview."
        ),
        anchor="w",
    )
    footer.pack(fill="x", padx=10, pady=(8, 10))
    return cam


def main():
    # Basic preflight: warn if venv python not found
    if not VENV_PYTHON.exists():
        print(f"Warning: venv Python not found at {VENV_PYTHON}")
    root = tk.Tk()
    cam = build_ui(root)

    def on_close():
        try:
            cam.stop()
        except Exception:
            pass
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
