#

import os
import platform
import subprocess
import ctranslate2
from tkinter import Tk, filedialog
from faster_whisper import WhisperModel
def ask_yes_or_no(question):
    while True:
        answer = input(question + " (Y/N): ").strip().upper()
        if answer in ("Y", "N"):
            return answer == "Y"
        print("Please type Y or N.")


def ask_ram_gigabytes():
    if platform.system() =="Darwin":
        total_memory=int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]))
    else:
        total_memory= os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return total_memory / (1024**3)


def choose_model_size(ram_gigabytes):
    if ram_gigabytes < 4:
        return "tiny"
    if ram_gigabytes < 8:
        return "base"
    if ram_gigabytes < 16:
        return "small"
    if ram_gigabytes < 32:
        return "medium"
    return "large-v3"
def choose_file():
    Tk().withdraw()
    return filedialog.askopenfilename(
        title="Choose an audio or video file",
        filetypes=[
            ("Audio and video", ("*.mp3", "*.wav", "*.m4a", "*.flac", "*.mp4", "*.mov", "*.mkv", "*.webm")),
            ("All files", "*"),
        ],
    )
def detect_cuda():
    return ctranslate2.get_cuda_device_count()>0
def main():
    has_dedicated_gpu = detect_cuda()
    ram_gigabytes = ask_ram_gigabytes()
    print(f"Detected {ram_gigabytes:.0f} GB RAM, CUDA GPU: {has_dedicated_gpu}")
    model_size = choose_model_size(ram_gigabytes)
    if has_dedicated_gpu:
        device="cuda"
        compute_type="float16"
    elif has_dedicated_gpu and platform.system() =="Darwin ":
        device="mps"
        compute_type="int8"
    else:
        device="cpu"
        compute_type="int8"
        
    print(f"Loading Whisper model '{model_size}' on {device} ({compute_type})...")
    whisper_model = WhisperModel(model_size, device=device, compute_type=compute_type)
    print("Model loaded.")
    path_to_file=choose_file()
    segments, info = whisper_model.transcribe(path_to_file)

    for segment in segments:
        print(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}")


if __name__ == "__main__":
    main()