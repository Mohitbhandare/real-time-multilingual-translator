from src.ocr.image_preprocess import ImagePreprocessor
from src.ocr.ocr_engine import OCREngine

from src.language.text_language_detector import (
    TextLanguageDetector
)

from src.translation.indic_translator import (
    IndicTranslator
)


def main():

    target_language = "en"

    # -----------------------------
    # LOAD COMPONENTS
    # -----------------------------

    processor = ImagePreprocessor()

    ocr = OCREngine()

    detector = TextLanguageDetector()

    translator = IndicTranslator()

    # -----------------------------
    # FIND IMAGE
    # -----------------------------

    image_path = processor.find_image(
        "data/input_image"
    )

    # -----------------------------
    # PREPROCESS IMAGE
    # -----------------------------

    processed_image = processor.preprocess(
        image_path
    )

    # -----------------------------
    # OCR
    # -----------------------------

    detected_text = ocr.extract_text(
        processed_image
    )

    if not detected_text:

        print("\nNo text detected")

        return

    # -----------------------------
    # LANGUAGE DETECTION
    # -----------------------------

    language = detector.detect_language(
        detected_text
    )

    # -----------------------------
    # TRANSLATION
    # -----------------------------

    translated_text = translator.translate(
        detected_text,
        source_language=language,
        target_language=target_language
    )

    # -----------------------------
    # OUTPUT
    # -----------------------------

    print("\n" + "=" * 50)

    print("Detected Language:")
    print(language)

    print("\nOriginal Text:")
    print(detected_text)

    print("\nTranslated Text:")
    print(translated_text)

    print("=" * 50)


if __name__ == "__main__":

    main()