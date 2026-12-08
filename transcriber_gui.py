import os
import platform
import queue
import subprocess
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

MODEL_SIZES = ["auto", "tiny", "base", "small", "medium", "large-v3"]
LANGUAGES = ["auto", "en", "lv", "ru", "de", "fr", "es", "it", "pl", "lt", "et", "uk"]
EXTENSIONS = ["mp3", "wav", "m4a", "flac", "ogg", "mp4", "mov", "mkv", "webm"]


def get_ram_gigabytes():
    if platform.system() == "Darwin":
        total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]))
    else:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return total / (1024 ** 3)


def auto_model_size(ram):
    if ram < 4:
        return "tiny"
    if ram < 8:
        return "base"
    if ram < 16:
        return "small"
    if ram < 32:
        return "medium"
    return "large-v3"


def format_timestamp(seconds, srt=False):
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    if srt:
        return f"{h:02}:{m:02}:{s:02},{ms:03}"
    return f"{h:02}:{m:02}:{s:02}" if h else f"{m:02}:{s:02}"


class TranscriberApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Transcriber")
        self.root.geometry("820x600")
        self.root.minsize(600, 400)

        self.messages = queue.Queue()
        self.cancel_event = threading.Event()
        self.worker = None
        self.segments = []
        self.loaded_model = None
        self.loaded_model_key = None

        self.file_var = tk.StringVar()
        self.model_var = tk.StringVar(value="auto")
        self.language_var = tk.StringVar(value="auto")
        self.timestamps_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Choose a file to begin.")

        self.build_ui()
        self.root.after(100, self.process_messages)

    # ---------- UI ----------
    def build_ui(self):
        pad = {"padx": 8, "pady": 4}

        top = ttk.Frame(self.root)
        top.pack(fill="x", **pad)
        ttk.Label(top, text="File:").pack(side="left")
        ttk.Entry(top, textvariable=self.file_var).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(top, text="Browse…", command=self.browse).pack(side="left")

        options = ttk.Frame(self.root)
        options.pack(fill="x", **pad)
        ttk.Label(options, text="Model:").pack(side="left")
        ttk.Combobox(options, textvariable=self.model_var, values=MODEL_SIZES,
                     state="readonly", width=10).pack(side="left", padx=(4, 16))
        ttk.Label(options, text="Language:").pack(side="left")
        ttk.Combobox(options, textvariable=self.language_var, values=LANGUAGES,
                     width=8).pack(side="left", padx=(4, 16))
        ttk.Checkbutton(options, text="Show timestamps", variable=self.timestamps_var,
                        command=self.redraw_text).pack(side="left")

        buttons = ttk.Frame(self.root)
        buttons.pack(fill="x", **pad)
        self.start_button = ttk.Button(buttons, text="Transcribe", command=self.start)
        self.start_button.pack(side="left")
        self.cancel_button = ttk.Button(buttons, text="Cancel", command=self.cancel, state="disabled")
        self.cancel_button.pack(side="left", padx=6)
        self.save_button = ttk.Button(buttons, text="Save…", command=self.save, state="disabled")
        self.save_button.pack(side="right")
        ttk.Button(buttons, text="Copy", command=self.copy).pack(side="right", padx=6)

        self.progress = ttk.Progressbar(self.root, mode="determinate", maximum=100)
        self.progress.pack(fill="x", **pad)

        text_frame = ttk.Frame(self.root)
        text_frame.pack(fill="both", expand=True, **pad)
        self.text = tk.Text(text_frame, wrap="word", font=("TkDefaultFont", 11))
        scrollbar = ttk.Scrollbar(text_frame, command=self.text.yview)
        self.text.configure(yscrollcommand=scrollbar.set)
        self.text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.text.tag_configure("time", foreground="gray")

        ttk.Label(self.root, textvariable=self.status_var, anchor="w").pack(fill="x", **pad)

    def browse(self):
        patterns = " ".join(f"*.{e} *.{e.upper()}" for e in EXTENSIONS)
        path = filedialog.askopenfilename(
            title="Choose an audio or video file",
            filetypes=[("Audio and video", patterns), ("All files", "*")],
        )
        if path:
            self.file_var.set(path)

    # ---------- Transcription ----------
    def start(self):
        path = self.file_var.get().strip()
        if not path or not os.path.isfile(path):
            messagebox.showerror("No file", "Please choose an existing audio or video file.")
            return

        self.segments.clear()
        self.text.delete("1.0", "end")
        self.progress["value"] = 0
        self.cancel_event.clear()
        self.set_running(True)

        language = self.language_var.get().strip()
        self.worker = threading.Thread(
            target=self.transcribe_worker,
            args=(path, self.model_var.get(), None if language in ("", "auto") else language),
            daemon=True,
        )
        self.worker.start()

    def cancel(self):
        self.cancel_event.set()
        self.status_var.set("Cancelling…")

    def transcribe_worker(self, path, model_choice, language):
        send = self.messages.put
        try:
            import ctranslate2
            from faster_whisper import WhisperModel

            if ctranslate2.get_cuda_device_count() > 0:
                device, compute_type = "cuda", "float16"
            else:
                device, compute_type = "cpu", "int8"

            ram = get_ram_gigabytes()
            size = auto_model_size(ram) if model_choice == "auto" else model_choice
            key = (size, device, compute_type)

            if self.loaded_model_key != key:
                send(("status", f"Loading model '{size}' on {device} ({compute_type})… "
                                "first run downloads it, this can take a while."))
                self.loaded_model = WhisperModel(size, device=device, compute_type=compute_type)
                self.loaded_model_key = key

            send(("status", "Transcribing…"))
            segments, info = self.loaded_model.transcribe(path, language=language)
            duration = info.duration or 0
            send(("status", f"Transcribing… detected language: {info.language} "
                            f"({info.language_probability:.0%})"))

            for segment in segments:
                if self.cancel_event.is_set():
                    send(("done", "Cancelled."))
                    return
                send(("segment", segment.start, segment.end, segment.text.strip()))
                if duration:
                    send(("progress", min(100, segment.end / duration * 100)))

            send(("progress", 100))
            send(("done", f"Done — model '{size}', language '{info.language}'."))
        except Exception as error:
            send(("error", f"{type(error).__name__}: {error}"))

    def process_messages(self):
        try:
            while True:
                kind, *data = self.messages.get_nowait()
                if kind == "status":
                    self.status_var.set(data[0])
                elif kind == "segment":
                    self.segments.append(tuple(data))
                    self.append_segment(*data)
                elif kind == "progress":
                    self.progress["value"] = data[0]
                elif kind == "done":
                    self.status_var.set(data[0])
                    self.set_running(False)
                elif kind == "error":
                    self.status_var.set("Error.")
                    self.set_running(False)
                    messagebox.showerror("Transcription failed", data[0])
        except queue.Empty:
            pass
        self.root.after(100, self.process_messages)

    # ---------- Output ----------
    def append_segment(self, start, end, text):
        if self.timestamps_var.get():
            self.text.insert("end", f"[{format_timestamp(start)} → {format_timestamp(end)}] ", "time")
        self.text.insert("end", text + "\n")
        self.text.see("end")

    def redraw_text(self):
        self.text.delete("1.0", "end")
        for segment in self.segments:
            self.append_segment(*segment)

    def set_running(self, running):
        self.start_button.configure(state="disabled" if running else "normal")
        self.cancel_button.configure(state="normal" if running else "disabled")
        self.save_button.configure(state="disabled" if running or not self.segments else "normal")
        if running:
            self.save_button.configure(state="disabled")

    def copy(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.text.get("1.0", "end-1c"))
        self.status_var.set("Copied to clipboard.")

    def save(self):
        base = os.path.splitext(os.path.basename(self.file_var.get()))[0] or "transcript"
        path = filedialog.asksaveasfilename(
            title="Save transcript",
            initialfile=base + ".txt",
            defaultextension=".txt",
            filetypes=[("Plain text", "*.txt"), ("Subtitles (SRT)", "*.srt")],
        )
        if not path:
            return
        with open(path, "w", encoding="utf-8") as file:
            if path.lower().endswith(".srt"):
                for i, (start, end, text) in enumerate(self.segments, 1):
                    file.write(f"{i}\n{format_timestamp(start, True)} --> "
                               f"{format_timestamp(end, True)}\n{text}\n\n")
            else:
                file.write(self.text.get("1.0", "end-1c") + "\n")
        self.status_var.set(f"Saved to {path}")


def main():
    root = tk.Tk()
    try:
        ttk.Style().theme_use("clam")
    except tk.TclError:
        pass
    TranscriberApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
