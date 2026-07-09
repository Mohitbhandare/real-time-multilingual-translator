from src.audio.recorder import record_audio
from src.speech.whisper_model import WhisperSTT
from src.translation.indic_translator import IndicTranslator
from src.audio.preprocess import AudioPreprocessor


def main():

    whisper = WhisperSTT()

    translator = IndicTranslator()
    
    processor = AudioPreprocessor()
    
    # # Record
    raw_audio = record_audio()

    # # Clean Audio
    clean_audio = processor.preprocess(raw_audio)


    text, language = whisper.transcribe(clean_audio)
    # text = "नमस्कार मित्र-मैत्रिणींनो आज आपण डॉक्टर मराठी निबंध बघणार आहोत. ज्याप्रमाणे सैनिक आपल्या देशाचे रक्षण करतो त्याप्रमाणे डॉक्टर आपल्या आरोग्याचे रक्षण करतात. प्राध्यापक, इंजिनियरप्रमाणेच डॉक्टरचे समाजात एक महत्त्वाचे स्थान असते. डॉक्टरांकडे समाज आदराच्या दृष्टीने पाहतो."

    english = translator.translate(
        text,
        src_lang="mar_Deva",
        tgt_lang="eng_Latn"
    )

    print("\nDetected Language :", language)

    print("\nOriginal Text :")

    print(text)

    print("\nEnglish Translation :")

    print(english)


if __name__ == "__main__":
    main()