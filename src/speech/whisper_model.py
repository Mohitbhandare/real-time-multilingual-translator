from faster_whisper import WhisperModel


class WhisperSTT:

    def __init__(self):
        print("Loading Whisper Model...")

        self.model = WhisperModel(
            "small",
            device="cpu",
            compute_type="int8"
        )

        print("✅ Whisper Loaded Successfully")

    def transcribe(self, audio_path):

        segments, info = self.model.transcribe(
            audio_path,
            language="mr",
            beam_size=5,
            task="transcribe",
            vad_filter=True,
            temperature=0
        )

        text = ""

        for segment in segments:
            text += segment.text + " "

        return text.strip(), info.language