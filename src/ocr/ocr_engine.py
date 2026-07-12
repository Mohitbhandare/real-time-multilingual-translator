from paddleocr import PaddleOCR


class OCREngine:

    def __init__(self):

        print("\nLoading OCR Engine...")

        self.ocr = PaddleOCR(
            lang="hi",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=True
        )

        print(
            "OCR Engine Loaded Successfully"
        )

    def extract_text(self, image_path):

        print("\nExtracting Text...")

        results = self.ocr.predict(
            input=image_path
        )

        detected_texts = []

        for result in results:

            data = result.json

            if callable(data):
                data = data()

            result_data = data.get(
                "res",
                data
            )

            texts = result_data.get(
                "rec_texts",
                []
            )

            scores = result_data.get(
                "rec_scores",
                []
            )

            for index, text in enumerate(texts):

                text = text.strip()

                if not text:
                    continue

                confidence = 0.0

                if index < len(scores):

                    confidence = float(
                        scores[index]
                    )

                if confidence >= 0.50:

                    detected_texts.append(
                        text
                    )

                    print(
                        f"{text} "
                        f"({confidence:.2f})"
                    )

        final_text = " ".join(
            detected_texts
        )

        return final_text