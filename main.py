from faster_whisper import WhisperModel


def ask_yes_or_no(question):
    while True:
        answer = input(question + " (Y/N): ").strip().upper()
        if answer in ("Y", "N"):
            return answer == "Y"
        print("Please type Y or N.")


def ask_ram_gigabytes():
    while True:
        try:
            ram_gigabytes = int(input("How much RAM does your device have (in GB)? "))
        except ValueError:
            print("Please type a whole number.")
            continue
        if ram_gigabytes <= 0:
            print("That is not a valid RAM amount.")
            continue
        return ram_gigabytes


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


def main():
    has_dedicated_gpu = ask_yes_or_no("Does your device have a dedicated GPU?")
    ram_gigabytes = ask_ram_gigabytes()

    model_size = choose_model_size(ram_gigabytes)
    if has_dedicated_gpu:
        device = "cuda"
        compute_type = "float16"
    else:
        device = "cpu"
        compute_type = "int8"

    print(f"Loading Whisper model '{model_size}' on {device} ({compute_type})...")
    whisper_model = WhisperModel(model_size, device=device, compute_type=compute_type)
    print("Model loaded.")
    return whisper_model


if __name__ == "__main__":
    main()