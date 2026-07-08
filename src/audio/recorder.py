import sounddevice as sd
import soundfile as sf
from pathlib import Path

# Audio Configuration
SAMPLE_RATE = 16000
CHANNELS = 1
DURATION = 5  # seconds

# Output Folder
OUTPUT_DIR = Path("data/input_audio")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "input.wav"


def record_audio():
    print("\n🎤 Speak now...")

    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32"
    )

    sd.wait()

    sf.write(OUTPUT_FILE, audio, SAMPLE_RATE)

    print(f"\n✅ Audio saved at:\n{OUTPUT_FILE}")

    return str(OUTPUT_FILE)


if __name__ == "__main__":
    record_audio()