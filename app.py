from src.audio.recorder import record_audio
from src.speech.whisper_model import WhisperSTT


def main():

    whisper = WhisperSTT()

    audio_path = record_audio()

    text, language = whisper.transcribe(audio_path)

    print("\nDetected Language :", language)

    print("\nRecognized Text :")

    print(text)


if __name__ == "__main__":
    main()