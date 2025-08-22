import torch
import torch.nn as nn
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, AutoTokenizer
from PIL import Image
import logging
import numpy as np
import os
import sys

# Thêm debug logging ngay từ đầu
print("🔍 Starting script execution...")
print(f"Python version: {sys.version}")
print(f"PyTorch version: {torch.__version__}")
print(f"Current working directory: {os.getcwd()}")

# Setup logging với format rõ ràng hơn
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),  # Ensure output goes to stdout
        logging.FileHandler("trocr_test.log"),  # Also save to file
    ],
)
logger = logging.getLogger(__name__)

# Test logging ngay lập tức
print("🔍 Testing logging...")
logger.info("Logger is working correctly!")
print("🔍 Logging test completed")


class TrOCRGenerationTester:
    def __init__(self, model_path, tokenizer_path, processor_path):
        print(f"🔍 Initializing TrOCRGenerationTester...")
        print(f"Model path: {model_path}")
        print(f"Tokenizer path: {tokenizer_path}")
        print(f"Processor path: {processor_path}")

        try:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"🔍 Using device: {self.device}")
            logger.info(f"Using device: {self.device}")

            # Check if paths exist
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model path not found: {model_path}")
            if not os.path.exists(tokenizer_path):
                raise FileNotFoundError(f"Tokenizer path not found: {tokenizer_path}")
            if not os.path.exists(processor_path):
                raise FileNotFoundError(f"Processor path not found: {processor_path}")

            print("🔍 Loading model components...")

            # Load components with error handling
            print("  Loading model...")
            self.model = VisionEncoderDecoderModel.from_pretrained(model_path)
            print("  ✅ Model loaded successfully")

            print("  Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
            print("  ✅ Tokenizer loaded successfully")

            print("  Loading processor...")
            self.processor = TrOCRProcessor.from_pretrained(processor_path)
            print("  ✅ Processor loaded successfully")

            # Setup tokenizer cho PhoBERT
            print("🔍 Setting up tokenizer...")
            self._setup_tokenizer()

            print("🔍 Fixing model config...")
            self._fix_model_config()

            print("🔍 Moving model to device...")
            self.model.to(self.device)
            self.model.eval()
            print("🔍 ✅ Initialization completed successfully!")

        except Exception as e:
            print(f"🔍 ❌ Error during initialization: {e}")
            logger.error(f"Initialization failed: {e}")
            import traceback

            print(f"🔍 Full traceback: {traceback.format_exc()}")
            raise

    def _setup_tokenizer(self):
        """Setup tokenizer tương tự như trong training code"""
        print("🔍 Setting up tokenizer...")
        logger.info("=== SETTING UP TOKENIZER ===")

        try:
            if self.tokenizer.bos_token is None:
                self.tokenizer.bos_token = self.tokenizer.cls_token
                print(f"  Set BOS token to CLS: {self.tokenizer.cls_token}")
                logger.info(f"Set BOS token to CLS: {self.tokenizer.cls_token}")

            if self.tokenizer.eos_token is None:
                self.tokenizer.eos_token = self.tokenizer.sep_token
                print(f"  Set EOS token to SEP: {self.tokenizer.sep_token}")
                logger.info(f"Set EOS token to SEP: {self.tokenizer.sep_token}")

            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.unk_token
                print(f"  Set PAD token to UNK: {self.tokenizer.unk_token}")
                logger.info(f"Set PAD token to UNK: {self.tokenizer.unk_token}")

            # Test tokenization
            test_text = "Xin chào Việt Nam"
            tokens = self.tokenizer.encode(test_text)
            decoded = self.tokenizer.decode(tokens, skip_special_tokens=True)

            print(f"  Test tokenization:")
            print(f"    Original: '{test_text}'")
            print(f"    Tokens: {tokens}")
            print(f"    Decoded: '{decoded}'")

            logger.info(f"Test tokenization:")
            logger.info(f"  Original: '{test_text}'")
            logger.info(f"  Tokens: {tokens}")
            logger.info(f"  Decoded: '{decoded}'")

        except Exception as e:
            print(f"🔍 ❌ Error in tokenizer setup: {e}")
            logger.error(f"Tokenizer setup failed: {e}")
            raise

    def _fix_model_config(self):
        """Fix model config tương tự như trong training"""
        print("🔍 Fixing model config...")
        logger.info("=== FIXING MODEL CONFIG ===")

        try:
            model_vocab = self.model.decoder.config.vocab_size
            tokenizer_vocab = len(self.tokenizer)

            print(f"  Model decoder vocab size: {model_vocab}")
            print(f"  Tokenizer vocab size: {tokenizer_vocab}")

            logger.info(f"Model decoder vocab size: {model_vocab}")
            logger.info(f"Tokenizer vocab size: {tokenizer_vocab}")

            if model_vocab != tokenizer_vocab:
                print(f"  ⚠️ Vocab size mismatch! Resizing embeddings...")
                logger.warning(f"Vocab size mismatch! Resizing embeddings...")
                self.model.decoder.resize_token_embeddings(tokenizer_vocab)
                print(f"  ✅ Embeddings resized to {tokenizer_vocab}")
                logger.info(f"✅ Embeddings resized to {tokenizer_vocab}")

            self.model.config.decoder_start_token_id = (
                self.tokenizer.bos_token_id or self.tokenizer.cls_token_id
            )
            self.model.config.eos_token_id = (
                self.tokenizer.eos_token_id or self.tokenizer.sep_token_id
            )
            self.model.config.pad_token_id = self.tokenizer.pad_token_id
            self.model.config.vocab_size = tokenizer_vocab

            if (
                hasattr(self.tokenizer, "cls_token_id")
                and self.tokenizer.bos_token_id is None
            ):
                self.model.config.decoder_start_token_id = self.tokenizer.cls_token_id
                print(f"  Using CLS token as BOS: {self.tokenizer.cls_token_id}")
                logger.info(f"Using CLS token as BOS: {self.tokenizer.cls_token_id}")

            print(f"  Model config updated:")
            print(f"    BOS token: {self.model.config.decoder_start_token_id}")
            print(f"    EOS token: {self.model.config.eos_token_id}")
            print(f"    PAD token: {self.model.config.pad_token_id}")

            logger.info(f"Model config updated:")
            logger.info(f"  - BOS token: {self.model.config.decoder_start_token_id}")
            logger.info(f"  - EOS token: {self.model.config.eos_token_id}")
            logger.info(f"  - PAD token: {self.model.config.pad_token_id}")

        except Exception as e:
            print(f"🔍 ❌ Error in model config fix: {e}")
            logger.error(f"Model config fix failed: {e}")
            raise

    def test_basic_generation(self):
        """Test cơ bản với random input"""
        print("🔍 Testing basic generation...")
        logger.info("=== TESTING BASIC GENERATION ===")

        try:
            batch_size = 1
            channels = 3
            height, width = 384, 384

            print(
                f"  Creating random input tensor: {batch_size}x{channels}x{height}x{width}"
            )
            pixel_values = torch.randn(batch_size, channels, height, width).to(
                self.device
            )

            with torch.no_grad():
                print("  Generating text...")
                generated_ids = self.model.generate(
                    pixel_values,
                    max_length=20,
                    min_length=3,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    bos_token_id=self.tokenizer.bos_token_id,
                    repetition_penalty=1.1,
                )

                print(f"  Generated token IDs: {generated_ids[0].tolist()}")
                text = self.tokenizer.batch_decode(
                    generated_ids, skip_special_tokens=True
                )[0]
                print(f"  Generated text: '{text}'")

                logger.info(f"Generated token IDs: {generated_ids[0].tolist()}")
                logger.info(f"Generated text: '{text}'")

                if len(text.strip()) > 0:
                    print("  ✅ Basic generation SUCCESS!")
                    logger.info("✅ Basic generation SUCCESS!")
                else:
                    print("  ❌ Basic generation produced empty text")
                    logger.warning("❌ Basic generation produced empty text")

        except Exception as e:
            print(f"🔍 ❌ Error in basic generation test: {e}")
            logger.error(f"Basic generation test failed: {e}")
            import traceback

            print(f"🔍 Full traceback: {traceback.format_exc()}")
            raise

    def test_with_real_image(self, image_path):
        """Test với image thật"""
        print(f"🔍 Testing with real image: {image_path}")
        logger.info(f"=== TESTING WITH REAL IMAGE: {image_path} ===")

        if not os.path.exists(image_path):
            print(f"❌ Image not found: {image_path}")
            logger.error(f"Image not found: {image_path}")
            return

        try:
            # Load and process image
            print("  Loading image...")
            image = Image.open(image_path).convert("RGB")
            print(f"  Original image size: {image.size}")
            logger.info(f"Original image size: {image.size}")

            # Process image
            print("  Processing image...")
            processed = self.processor(images=image, return_tensors="pt")
            pixel_values = processed.pixel_values.to(self.device)
            print(f"  Processed image shape: {pixel_values.shape}")
            logger.info(f"Processed image shape: {pixel_values.shape}")

            with torch.no_grad():
                print("  Generating text from real image...")
                generated_ids = self.model.generate(
                    pixel_values,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    bos_token_id=self.tokenizer.bos_token_id,
                    max_length=50,
                    min_length=3,
                    num_beams=4,
                    do_sample=False,
                    early_stopping=True,
                    no_repeat_ngram_size=2,
                    repetition_penalty=1.2,
                )

                text = self.tokenizer.batch_decode(
                    generated_ids, skip_special_tokens=True
                )[0]
                print(f"  Generated text from real image: '{text}'")
                logger.info(f"Generated text from real image: '{text}'")

                if len(text.strip()) > 0:
                    print("  ✅ Real image generation SUCCESS!")
                    print(f"     Generated {len(text.split())} words")
                    logger.info("✅ Real image generation SUCCESS!")
                    logger.info(f"   Generated {len(text.split())} words")
                else:
                    print("  ❌ Real image generation produced empty text")
                    logger.warning("❌ Real image generation produced empty text")

        except Exception as e:
            print(f"🔍 ❌ Error in real image test: {e}")
            logger.error(f"Real image test failed: {e}")
            import traceback

            print(f"🔍 Full traceback: {traceback.format_exc()}")

    def run_basic_tests(self, image_path=None):
        """Chạy basic tests"""
        print("🚀 STARTING BASIC GENERATION TESTS")
        logger.info("🚀 STARTING BASIC GENERATION TESTS")

        try:
            self.test_basic_generation()

            if image_path and os.path.exists(image_path):
                self.test_with_real_image(image_path)
            else:
                print(f"🔍 Skipping real image test (path not found: {image_path})")

            print("🏁 BASIC TESTS COMPLETED")
            logger.info("🏁 BASIC TESTS COMPLETED")

        except Exception as e:
            print(f"🔍 ❌ Error in basic tests: {e}")
            logger.error(f"Basic tests failed: {e}")
            import traceback

            print(f"🔍 Full traceback: {traceback.format_exc()}")


def main():
    print("🔍 Starting main function...")

    # Paths
    model_path = "fixed_trocr_phobert"
    tokenizer_path = "fixed_trocr_phobert/tokenizer"
    processor_path = "fixed_trocr_phobert/processor"
    test_image_path = "/home/stackops/Document_OCR_T3/data/output/image_snippets/invoices_001_bbox_2.png"

    print(f"🔍 Checking paths...")
    print(f"  Model path exists: {os.path.exists(model_path)}")
    print(f"  Tokenizer path exists: {os.path.exists(tokenizer_path)}")
    print(f"  Processor path exists: {os.path.exists(processor_path)}")
    print(f"  Test image exists: {os.path.exists(test_image_path)}")

    try:
        print("🔍 Creating TrOCRGenerationTester...")
        tester = TrOCRGenerationTester(model_path, tokenizer_path, processor_path)

        print("🔍 Running basic tests...")
        tester.run_basic_tests(
            test_image_path if os.path.exists(test_image_path) else None
        )

        print("🔍 ✅ All tests completed successfully!")

    except Exception as e:
        print(f"🔍 ❌ Test failed: {e}")
        logger.error(f"Test failed: {e}")
        import traceback

        print(f"🔍 Full traceback: {traceback.format_exc()}")
        logger.error(traceback.format_exc())


if __name__ == "__main__":
    print("🔍 Script started...")
    main()
    print("🔍 Script finished.")
