from langdetect import detect


class TextLanguageDetector:

    def detect_language(self, text):

        if not text.strip():

            raise ValueError(
                "Cannot detect language from empty text"
            )

        language = detect(text)

        return language