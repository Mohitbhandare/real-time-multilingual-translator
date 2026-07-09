import librosa
import noisereduce as nr
import soundfile as sf
from pathlib import Path


class AudioPreprocessor:

    def __init__(self):

        self.sample_rate = 16000

        self.output_dir = Path("data/input_audio")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def preprocess(self, input_path):

        print("\nCleaning Audio...")

        # Load audio
        audio, sr = librosa.load(
            input_path,
            sr=self.sample_rate,
            mono=True
        )

        # Noise Reduction
        clean_audio = nr.reduce_noise(
            y=audio,
            sr=sr
        )

        # Normalize volume
        clean_audio = librosa.util.normalize(clean_audio)

        output_path = self.output_dir / "clean_audio.wav"

        sf.write(
            output_path,
            clean_audio,
            sr
        )

        print("✅ Clean audio saved at:")
        print(output_path)

        return str(output_path)