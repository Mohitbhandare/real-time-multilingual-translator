import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

from IndicTransToolkit.processor import IndicProcessor


class IndicTranslator:

    def __init__(self):

        print("Loading IndicTrans2...")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model_name = "ai4bharat/indictrans2-indic-en-dist-200M"

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True
        )

        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_name,
            trust_remote_code=True
        ).to(self.device)

        self.processor = IndicProcessor(inference=True)

        print("✅ IndicTrans2 Loaded Successfully")

    def translate(
        self,
        text,
        src_lang="mar_Deva",
        tgt_lang="eng_Latn"
    ):

        batch = [text]

        batch = self.processor.preprocess_batch(
            batch,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
        )

        inputs = self.tokenizer(
            batch,
            truncation=True,
            padding="longest",
            return_tensors="pt"
        ).to(self.device)

        generated_tokens = self.model.generate(
            **inputs,
            max_length=256,
            num_beams=5
        )

        outputs = self.tokenizer.batch_decode(
            generated_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )

        outputs = self.processor.postprocess_batch(
            outputs,
            lang=tgt_lang
        )

        return outputs[0]