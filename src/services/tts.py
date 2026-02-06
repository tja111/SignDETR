import threading
import queue
import time

class TTSWorker:
    """
    Background TTS queue using pyttsx3 non-blocking loop to avoid
    'speak can only be used once at a time' errors when multiple
    speak requests are queued quickly.
    """
    def __init__(self):
        self.q: queue.Queue[str] = queue.Queue()
        self.thread: threading.Thread | None = None
        self.running = False
        self._engine = None

    def start(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        # signal loop to exit
        self.running = False
        try:
            self.q.put_nowait("")
        except Exception:
            pass
        # attempt to stop engine loop
        try:
            if self._engine:
                self._engine.stop()
                # endLoop if started
                try:
                    self._engine.endLoop()
                except Exception:
                    pass
        except Exception:
            pass

    def speak(self, text: str):
        if not text:
            return
        try:
            self.q.put_nowait(text)
        except Exception:
            pass

    def _loop(self):
        try:
            import pyttsx3
            self._engine = pyttsx3.init()
        except Exception:
            self._engine = None
        # Start non-blocking event loop for pyttsx3
        try:
            if self._engine:
                # False => non-blocking
                self._engine.startLoop(False)
        except Exception:
            # fallback: no loop, will run synchronously (still guarded)
            pass

        while self.running:
            # drain queue: add sayings to engine
            try:
                msg = self.q.get(timeout=0.2)
            except queue.Empty:
                msg = None
            if not self.running:
                break
            if self._engine and msg:
                try:
                    self._engine.say(msg)
                except Exception:
                    # swallow TTS errors to avoid crashing the worker
                    pass
            # iterate the engine loop
            try:
                if self._engine:
                    self._engine.iterate()
            except Exception:
                # if iterate fails, try to re-init engine once
                try:
                    import pyttsx3
                    self._engine = pyttsx3.init()
                    self._engine.startLoop(False)
                except Exception:
                    pass
            time.sleep(0.02)
