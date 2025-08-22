import torch
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    AutoTokenizer,
    AutoConfig,
)
import logging

# Cấu hình logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def init_models():
    try:
        logger.info("Starting Step 1: Initializing TrOCR and PhoBERT models...")

        # Tải TrOCR processor và model
        logger.info(
            "Loading TrOCR processor and model from microsoft/trocr-base-printed..."
        )
        processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
        trocr_model = VisionEncoderDecoderModel.from_pretrained(
            "microsoft/trocr-base-printed"
        )
        encoder = trocr_model.encoder
        logger.info("TrOCR model and encoder loaded successfully.")

        # Tải PhoBERT tokenizer và config
        logger.info("Loading PhoBERT tokenizer and config from vinai/phobert-base...")
        phobert_tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base")
        phobert_config = AutoConfig.from_pretrained("vinai/phobert-base")
        logger.info("PhoBERT tokenizer and config loaded successfully.")

        # Lưu các thành phần để dùng ở bước sau
        torch.save(encoder, "encoder.pth")
        processor.save_pretrained("processor")
        phobert_tokenizer.save_pretrained("phobert_tokenizer")
        phobert_config.save_pretrained("phobert_config")

        logger.info("Step 1 completed. Models and configs saved.")
    except Exception as e:
        logger.error(f"Error in Step 1: {str(e)}")


if __name__ == "__main__":
    init_models()
