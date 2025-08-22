import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm
import json
import logging
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, AutoTokenizer
import numpy as np
import os
from torch.optim.lr_scheduler import OneCycleLR
import random
from sklearn.model_selection import train_test_split
import warnings
import shutil
from underthesea import word_tokenize
import sys

# Suppress warnings
warnings.filterwarnings("ignore", category=FutureWarning)

logging.basicConfig(
    level=logging.INFO, format="%(message)s", stream=sys.stdout, force=True
)
logger = logging.getLogger(__name__)
sys.stdout.flush()

# Set environment variable for CUDA memory optimization
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def preprocess_vietnamese_text(text):
    """Word segmentation cho tiếng Việt"""
    try:
        # Word tokenize với underthesea
        words = word_tokenize(text, format="text")
        # Thay space bằng underscore để phù hợp với PhoBERT
        segmented_text = words.replace(" ", "_")
        return segmented_text
    except Exception as e:
        logger.warning(f"Word segmentation failed: {e}, using original text")
        return text.replace(" ", "_")  # Fallback: chỉ thay space bằng underscore


def check_model_compatibility(model, tokenizer):
    """Kiểm tra tương thích giữa model và tokenizer"""
    logger.info("=== CHECKING MODEL-TOKENIZER COMPATIBILITY ===")
    model_vocab = model.decoder.config.vocab_size
    tokenizer_vocab = len(tokenizer)
    logger.info(f"Model decoder vocab size: {model_vocab}")
    logger.info(f"Tokenizer vocab size: {tokenizer_vocab}")

    # THÊM VALIDATION CHO SPECIAL TOKENS
    vocab_size = len(tokenizer)
    special_tokens = {
        "bos": tokenizer.bos_token_id,
        "eos": tokenizer.eos_token_id,
        "pad": tokenizer.pad_token_id,
        "cls": tokenizer.cls_token_id,
        "sep": tokenizer.sep_token_id,
    }

    for name, token_id in special_tokens.items():
        if token_id is not None and (token_id >= vocab_size or token_id < 0):
            logger.error(
                f"Invalid {name} token ID: {token_id}, vocab size: {vocab_size}"
            )
            # Reset to safe values
            if name == "bos" and tokenizer.cls_token_id is not None:
                tokenizer.bos_token_id = tokenizer.cls_token_id
            elif name == "eos" and tokenizer.sep_token_id is not None:
                tokenizer.eos_token_id = tokenizer.sep_token_id

    # QUAN TRỌNG: Kiểm tra các special tokens
    logger.info(f"BOS token ID: {tokenizer.bos_token_id}")
    logger.info(f"EOS token ID: {tokenizer.eos_token_id}")
    logger.info(f"PAD token ID: {tokenizer.pad_token_id}")

    # Kiểm tra special tokens có hợp lệ không
    special_tokens = [
        tokenizer.bos_token_id,
        tokenizer.eos_token_id,
        tokenizer.pad_token_id,
    ]
    for token_id in special_tokens:
        if token_id is not None and (token_id >= tokenizer_vocab or token_id < 0):
            logger.error(
                f"Invalid special token ID: {token_id}, vocab size: {tokenizer_vocab}"
            )
            return None

    if model_vocab != tokenizer_vocab:
        logger.warning(f"Vocab size mismatch! Resizing embeddings...")
        model.decoder.resize_token_embeddings(tokenizer_vocab)
        logger.info(f"✅ Embeddings resized to {tokenizer_vocab}")

    # Cập nhật config
    model.config.decoder_start_token_id = (
        tokenizer.bos_token_id or tokenizer.cls_token_id
    )
    model.config.eos_token_id = tokenizer.eos_token_id or tokenizer.sep_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.vocab_size = tokenizer_vocab

    return model


def validate_tokenizer_setup(tokenizer):
    """Validate và setup tokenizer cho PhoBERT"""
    logger.info("=== VALIDATING TOKENIZER SETUP ===")
    if tokenizer.bos_token is None:
        tokenizer.bos_token = tokenizer.cls_token
        logger.info(f"Set BOS token to CLS: {tokenizer.cls_token}")

    if tokenizer.eos_token is None:
        tokenizer.eos_token = tokenizer.sep_token
        logger.info(f"Set EOS token to SEP: {tokenizer.sep_token}")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token
        logger.info(f"Set PAD token to UNK: {tokenizer.unk_token}")

    test_text = "Xin chào Việt Nam"
    tokens = tokenizer.encode(test_text)
    decoded = tokenizer.decode(tokens, skip_special_tokens=True)
    logger.info(f"Test tokenization:")
    logger.info(f"  Original: '{test_text}'")
    logger.info(f"  Tokens: {tokens}")
    logger.info(f"  Decoded: '{decoded}'")

    return tokenizer


def check_tensor_health(tensor, name, detailed=False):
    """Kiểm tra tensor có NaN/Inf"""
    if tensor is None:
        logger.error(f"{name}: Tensor is None")
        return False

    has_nan = torch.isnan(tensor).any().item()
    has_inf = torch.isinf(tensor).any().item()

    if has_nan or has_inf or detailed:
        min_val = tensor.min().item()
        max_val = tensor.max().item()
        mean_val = tensor.mean().item()
        std_val = tensor.std().item()

        logger.info(f"{name} - Shape: {tensor.shape}")
        logger.info(
            f"{name} - Stats: Min={min_val:.6f}, Max={max_val:.6f}, Mean={mean_val:.6f}, Std={std_val:.6f}"
        )

        if has_nan:
            nan_count = torch.isnan(tensor).sum().item()
            logger.error(f"{name}: Contains {nan_count} NaN values!")
            return False

        if has_inf:
            inf_count = torch.isinf(tensor).sum().item()
            logger.error(f"{name}: Contains {inf_count} Inf values!")
            return False

    return True


def debug_generation_during_training(
    model, tokenizer, processor, device, step, val_data
):
    """Debug generation quality during training"""
    if step % 100 == 0:
        model.eval()
        try:
            item = random.choice(val_data)
            image = Image.open(item["image_path"]).convert("RGB")

            with torch.no_grad():
                pixel_values = processor(
                    images=image, return_tensors="pt"
                ).pixel_values.to(device)
                generated_ids = model.generate(
                    pixel_values,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    bos_token_id=tokenizer.bos_token_id,
                    max_length=128,
                    num_beams=8,
                    do_sample=False,
                    early_stopping=True,
                    no_repeat_ngram_size=2,
                )
                text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[
                    0
                ]
                # Xử lý ground truth giống như trong training
                gt_processed = item["text"]
                logger.info(
                    f"Step {step} Generated: '{text}' | Ground Truth: '{gt_processed}'"
                )
        except Exception as e:
            logger.warning(f"Debug generation failed: {e}")
        finally:
            model.train()


class OptimizedOCRDataset(Dataset):
    def __init__(
        self, data_list, tokenizer, processor, max_length=128, target_size=(384, 384)
    ):
        logger.info("=== INITIALIZING OPTIMIZED OCR DATASET ===")
        self.tokenizer = tokenizer
        self.processor = processor
        self.max_length = max_length
        self.target_size = target_size
        self.data = data_list
        logger.info(f"Dataset initialized with {len(self.data)} samples")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        max_retries = 3
        for retry in range(max_retries):
            try:
                # Get a valid index
                actual_idx = idx % len(self.data)
                item = self.data[actual_idx]

                # Load and process image
                image = Image.open(item["image_path"]).convert("RGB")

                # Validate image
                if image.size[0] == 0 or image.size[1] == 0:
                    raise ValueError(f"Invalid image dimensions: {image.size}")

                # Resize with padding
                width, height = image.size
                target_width, target_height = self.target_size
                scale = min(target_width / width, target_height / height)
                new_width = int(width * scale)
                new_height = int(height * scale)

                image_resized = image.resize(
                    (new_width, new_height), Image.Resampling.LANCZOS
                )

                # Create padded image with white background
                padded_image = Image.new("RGB", self.target_size, (255, 255, 255))
                paste_x = (target_width - new_width) // 2
                paste_y = (target_height - new_height) // 2
                padded_image.paste(image_resized, (paste_x, paste_y))

                # Process image
                processed = self.processor(images=padded_image, return_tensors="pt")
                pixel_values = processed.pixel_values.squeeze(0)

                # Validate pixel values
                if torch.isnan(pixel_values).any() or torch.isinf(pixel_values).any():
                    raise ValueError("Invalid pixel values detected")

                # Process text
                text = item["text"].strip()
                if not text:
                    raise ValueError("Empty text")

                # Clean and truncate text
                text = " ".join(text.split())
                if len(text) > 150:
                    text = text[:150]

                # Tokenize text
                encoded = self.tokenizer(
                    text,
                    padding="max_length",
                    max_length=self.max_length,
                    truncation=True,
                    return_tensors="pt",
                )

                labels = encoded["input_ids"].squeeze()
                attention_mask = encoded["attention_mask"].squeeze()

                # Validate tokens
                vocab_size = len(self.tokenizer)
                invalid_mask = (labels >= vocab_size) | (labels < 0)
                if invalid_mask.any():
                    logger.warning(
                        f"Found {invalid_mask.sum()} invalid tokens, replacing with pad token"
                    )
                    labels[invalid_mask] = self.tokenizer.pad_token_id

                # Tạo decoder_input_ids TRƯỚC KHI thay đổi labels
                decoder_input_ids = labels.clone()
                decoder_input_ids[1:] = labels[:-1]
                decoder_input_ids[0] = (
                    self.tokenizer.bos_token_id or self.tokenizer.cls_token_id or 0
                )

                # Sau đó mới set pad tokens trong labels thành -100
                labels[labels == self.tokenizer.pad_token_id] = -100

                # Validate all tensors
                for tensor_name, tensor in [
                    ("pixel_values", pixel_values),
                    ("labels", labels),
                    ("decoder_input_ids", decoder_input_ids),
                    ("attention_mask", attention_mask),
                ]:
                    if tensor is None:
                        raise ValueError(f"{tensor_name} is None")
                    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                        raise ValueError(f"Invalid values in {tensor_name}")

                return {
                    "pixel_values": pixel_values,
                    "labels": labels,
                    "decoder_input_ids": decoder_input_ids,
                    "attention_mask": attention_mask,
                }

            except Exception as e:
                logger.warning(
                    f"Error processing item {actual_idx} (attempt {retry + 1}): {e}"
                )
                if retry < max_retries - 1:
                    # Try next item if current one fails
                    idx = (idx + 1) % len(self.data)
                    continue
                else:
                    # Return fallback data as last resort
                    logger.error(
                        f"Failed to process item after {max_retries} attempts, returning fallback"
                    )
                    return self._get_fallback_item()

        return self._get_fallback_item()

    def _get_fallback_item(self):
        """Return a valid fallback item when data processing fails"""
        bos_token_id = self.tokenizer.bos_token_id or self.tokenizer.cls_token_id or 0

        # Đảm bảo bos_token_id hợp lệ
        vocab_size = len(self.tokenizer)
        if bos_token_id >= vocab_size:
            bos_token_id = 0

        return {
            "pixel_values": torch.zeros((3, *self.target_size)),
            "labels": torch.full((self.max_length,), -100, dtype=torch.long),
            "decoder_input_ids": torch.full(
                (self.max_length,), bos_token_id, dtype=torch.long
            ),
            "attention_mask": torch.zeros(self.max_length, dtype=torch.long),
        }


def load_csv_data(csv_path):
    """Load and validate CSV data"""
    data = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            try:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",", 1)
                if len(parts) >= 2:
                    image_path = parts[0].strip()
                    text = parts[1].strip().strip('"')

                    # Make path absolute
                    if not os.path.isabs(image_path):
                        csv_dir = os.path.dirname(csv_path)
                        image_path = os.path.join(csv_dir, image_path)

                    # Validate image exists and is readable
                    if not os.path.exists(image_path):
                        logger.warning(f"Image not found: {image_path}")
                        continue

                    try:
                        with Image.open(image_path) as img:
                            if img.size[0] == 0 or img.size[1] == 0:
                                continue
                    except Exception as e:
                        logger.warning(f"Cannot read image {image_path}: {e}")
                        continue

                    # Validate text
                    text = text.strip()
                    if not text or len(text) < 1:
                        continue

                    data.append({"image_path": image_path, "text": text})

            except Exception as e:
                logger.warning(f"Error parsing line {line_num}: {e}")
                continue

    logger.info(f"Loaded {len(data)} valid samples from CSV")
    return data


def optimized_collate_fn(batch):
    """Fixed collate function with better error handling"""
    try:
        # Validate batch
        if not batch:
            raise ValueError("Empty batch")

        # Check if all items have required keys
        required_keys = [
            "pixel_values",
            "labels",
            "decoder_input_ids",
            "attention_mask",
        ]
        for i, item in enumerate(batch):
            if not isinstance(item, dict):
                raise ValueError(f"Batch item {i} is not a dictionary")
            for key in required_keys:
                if key not in item:
                    raise ValueError(f"Batch item {i} missing key: {key}")
                if item[key] is None:
                    raise ValueError(f"Batch item {i} has None value for key: {key}")

        # Stack tensors
        try:
            pixel_values = torch.stack([item["pixel_values"] for item in batch])
            labels = torch.stack([item["labels"] for item in batch])
            decoder_input_ids = torch.stack(
                [item["decoder_input_ids"] for item in batch]
            )
            attention_mask = torch.stack([item["attention_mask"] for item in batch])
        except Exception as e:
            raise ValueError(f"Error stacking tensors: {e}")

        # Clamp pixel values to reasonable range
        pixel_values = torch.clamp(pixel_values, -3.0, 3.0)

        # Validate final tensors
        for tensor_name, tensor in [
            ("pixel_values", pixel_values),
            ("labels", labels),
            ("decoder_input_ids", decoder_input_ids),
            ("attention_mask", attention_mask),
        ]:
            if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                raise ValueError(f"Invalid values in final {tensor_name}")

        return {
            "pixel_values": pixel_values,
            "labels": labels,
            "decoder_input_ids": decoder_input_ids,
            "decoder_attention_mask": attention_mask,
        }

    except Exception as e:
        logger.error(f"Collate error: {e}")
        # Return fallback batch
        batch_size = len(batch) if batch else 1

        return {
            "pixel_values": torch.zeros((batch_size, 3, 384, 384)),
            "labels": torch.zeros((batch_size, 128), dtype=torch.long),
            "decoder_input_ids": torch.zeros((batch_size, 128), dtype=torch.long),
            "decoder_attention_mask": torch.zeros((batch_size, 128), dtype=torch.long),
        }


def load_checkpoint(model, optimizer, scheduler, checkpoint_path):
    """Load checkpoint để tiếp tục train"""
    try:
        if not os.path.exists(checkpoint_path):
            logger.warning(f"Checkpoint not found: {checkpoint_path}")
            return 0, 0, float("inf")

        logger.info(f"Loading checkpoint from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

        # Load model state
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info("✅ Model state loaded")

        # Load optimizer state
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        logger.info("✅ Optimizer state loaded")

        # Load scheduler state if exists
        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            logger.info("✅ Scheduler state loaded")

        # Get training info
        start_epoch = checkpoint.get("epoch", 0)
        global_step = checkpoint.get("global_step", 0)
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))

        logger.info(
            f"Resuming from - Epoch: {start_epoch}, Step: {global_step}, Best Val Loss: {best_val_loss:.4f}"
        )

        return start_epoch, global_step, best_val_loss

    except Exception as e:
        logger.error(f"Failed to load checkpoint: {e}")
        return 0, 0, float("inf")


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    global_step,
    best_val_loss,
    checkpoint_dir,
    epoch_num,
):
    checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch_num}.pt")
    try:
        stat = shutil.disk_usage(checkpoint_dir)
        if stat.free < 5 * 1024 * 1024 * 1024:
            logger.warning(
                f"⚠️ Disk space low: {stat.free / 1024 / 1024 / 1024:.2f} GB free"
            )
            for f in os.listdir(checkpoint_dir):
                if f.startswith("epoch_") and f != f"epoch_{epoch_num}.pt":
                    os.remove(os.path.join(checkpoint_dir, f))
                    logger.info(f"Removed old checkpoint: {f}")

        torch.save(
            {
                "epoch": epoch,
                "global_step": global_step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
            },
            checkpoint_path,
        )
        logger.info(f"✅ Checkpoint saved at {checkpoint_path}")
    except Exception as e:
        logger.error(f"Failed to save checkpoint at {checkpoint_path}: {e}")
        pass


def train_optimized_model(
    model_path="fixed_trocr_phobert",
    dataset_path="/home/stackops/Document_OCR_T3/dataset_3.csv",
    tokenizer_path="fixed_trocr_phobert/tokenizer",
    processor_path="fixed_trocr_phobert/processor",
    num_epochs=10,  # Thay đổi từ 12 thành 20
    batch_size=4,
    learning_rate=5e-6,
    max_grad_norm=1.0,
    warmup_ratio=0.3,
    save_steps=500,
    eval_steps=2000,
    max_length=128,
    target_size=(384, 384),
    resume_from_checkpoint=None,
):
    try:
        logger.info("=== STARTING OPTIMIZED TrOCR-PhoBERT TRAINING ===")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {device}")

        if torch.cuda.is_available():
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logger.info(
                f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
            )

        # Load model components
        logger.info("Loading model components...")
        model = VisionEncoderDecoderModel.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        processor = TrOCRProcessor.from_pretrained(processor_path)

        # Setup tokenizer
        tokenizer = validate_tokenizer_setup(tokenizer)
        model = check_model_compatibility(model, tokenizer)
        model.to(device)

        # Enable gradient checkpointing
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            logger.info("✅ Gradient checkpointing enabled")

        # Load and validate dataset
        logger.info("Loading dataset...")
        raw_data = load_csv_data(dataset_path)

        if len(raw_data) == 0:
            logger.error("❌ No valid samples in dataset!")
            return False

        # Split dataset into train, validation, and test
        # First split: 80% train, 20% temp
        train_data, temp_data = train_test_split(
            raw_data, test_size=0.2, random_state=42
        )

        # Second split: 10% validation, 10% test from the 20% temp
        val_data, test_data = train_test_split(
            temp_data, test_size=0.5, random_state=42
        )

        logger.info(
            f"Train samples: {len(train_data)}, Val samples: {len(val_data)}, Test samples: {len(test_data)}"
        )
        logger.info(
            f"Split ratio - Train: {len(train_data)/len(raw_data)*100:.1f}%, Val: {len(val_data)/len(raw_data)*100:.1f}%, Test: {len(test_data)/len(raw_data)*100:.1f}%"
        )
        # Thêm vào đầu hàm train_optimized_model(), sau khi load model:
        # Thêm vào test code:
        logger.info("=== TESTING MODEL WITH SAMPLE DATA ===")
        try:
            sample_data = train_data[0]
            sample_dataset = OptimizedOCRDataset(
                [sample_data], tokenizer, processor, max_length, target_size
            )
            sample_item = sample_dataset[0]

            # Kiểm tra ranges chi tiết
            labels = sample_item["labels"]
            decoder_input_ids = sample_item["decoder_input_ids"]
            vocab_size = len(tokenizer)

            logger.info(f"Vocab size: {vocab_size}")
            logger.info(f"Labels range: {labels.min()}-{labels.max()}")
            logger.info(
                f"Decoder input IDs range: {decoder_input_ids.min()}-{decoder_input_ids.max()}"
            )

            # Kiểm tra có token nào vượt quá vocab không
            invalid_labels = (labels >= vocab_size) | (
                labels < -100
            )  # labels có thể là -100
            invalid_decoder = (decoder_input_ids >= vocab_size) | (
                decoder_input_ids < 0
            )  # decoder_input_ids phải >= 0

            if invalid_labels.any():
                logger.error(f"Invalid labels found: {labels[invalid_labels]}")
                return False
            if invalid_decoder.any():
                logger.error(
                    f"Invalid decoder input IDs found: {decoder_input_ids[invalid_decoder]}"
                )
                return False

            logger.info("✅ Token validation passed")
            # ... rest of test code ...
        except Exception as e:
            logger.error(f"❌ Model test failed: {e}")
            return False

        # Create datasets
        train_dataset = OptimizedOCRDataset(
            train_data, tokenizer, processor, max_length, target_size
        )
        val_dataset = OptimizedOCRDataset(
            val_data, tokenizer, processor, max_length, target_size
        )

        # Create data loaders
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=optimized_collate_fn,
            num_workers=2,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=optimized_collate_fn,
            num_workers=2,
            drop_last=False,
        )

        # Setup optimizer
        optimizer = AdamW(
            model.parameters(),
            lr=learning_rate,
            eps=1e-8,
            betas=(0.9, 0.999),
            weight_decay=0.01,
        )

        # Initialize training variables
        start_epoch, global_step, best_val_loss = 0, 0, float("inf")
        checkpoint_dir = "checkpoints_trocr_phobert_v4"
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Calculate total steps (sẽ được điều chỉnh sau khi load checkpoint)
        total_steps = len(train_dataloader) * num_epochs
        warmup_steps = int(total_steps * warmup_ratio)

        # Create scheduler
        scheduler = OneCycleLR(
            optimizer,
            max_lr=learning_rate * 3,
            total_steps=total_steps,
            pct_start=warmup_ratio,
            anneal_strategy="cos",
        )

        # Load checkpoint if resuming
        if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
            start_epoch, global_step, best_val_loss = load_checkpoint(
                model, optimizer, scheduler, resume_from_checkpoint
            )

            # Recalculate remaining steps và tạo lại scheduler nếu cần
            remaining_epochs = max(0, num_epochs - start_epoch)
            if remaining_epochs > 0:
                remaining_steps = len(train_dataloader) * remaining_epochs
                logger.info(
                    f"Remaining epochs: {remaining_epochs}, Remaining steps: {remaining_steps}"
                )

                # Tạo lại scheduler cho remaining steps
                scheduler = OneCycleLR(
                    optimizer,
                    max_lr=learning_rate * 3,
                    total_steps=remaining_steps,
                    pct_start=warmup_ratio,
                    anneal_strategy="cos",
                )
                logger.info("✅ Scheduler recreated for remaining training steps")
            else:
                logger.info(
                    f"Training already completed! Current epoch: {start_epoch}, Target: {num_epochs}"
                )
                return True

        logger.info(
            f"Starting training from epoch {start_epoch+1} to epoch {num_epochs}"
        )
        logger.info(
            f"Global step: {global_step}, Best validation loss: {best_val_loss:.4f}"
        )

        # Training loop
        for epoch in range(start_epoch, num_epochs):
            logger.info(f"=== EPOCH {epoch+1}/{num_epochs} ===")

            model.train()
            train_loss = 0.0
            train_steps = 0
            gradient_norms = []

            progress_bar = tqdm(train_dataloader, desc=f"Training Epoch {epoch+1}")

            for batch_idx, batch in enumerate(progress_bar):
                try:
                    # Skip empty or invalid batches
                    if not batch or not isinstance(batch, dict):
                        logger.warning(f"Skipping invalid batch at step {global_step}")
                        continue

                    pixel_values = batch["pixel_values"].to(device)
                    labels = batch["labels"].to(device)
                    decoder_input_ids = batch["decoder_input_ids"].to(device)
                    decoder_attention_mask = batch["decoder_attention_mask"].to(device)

                    # Skip if batch contains only padding
                    if labels.sum() == 0:
                        logger.warning(f"Skipping empty batch at step {global_step}")
                        continue

                    optimizer.zero_grad()
                    outputs = model(
                        pixel_values=pixel_values,
                        decoder_input_ids=decoder_input_ids,
                        decoder_attention_mask=decoder_attention_mask,
                        labels=labels,
                        return_dict=True,
                    )
                    loss = outputs.loss
                    # KIỂM TRA MỘT LẦN DUY NHẤT

                    if global_step == 1:  # Chỉ check ở step đầu tiên
                        logger.info("=== CHECKING LOSS CALCULATION ===")
                        logger.info(f"Labels shape: {labels.shape}")
                        logger.info(
                            f"Decoder input IDs shape: {decoder_input_ids.shape}"
                        )
                        logger.info(
                            f"Pad tokens in labels: {(labels == -100).sum().item()}"
                        )
                        logger.info(
                            f"Valid tokens in labels: {(labels != -100).sum().item()}"
                        )
                        logger.info(
                            f"Invalid tokens in decoder_input_ids: {(decoder_input_ids == -100).sum().item()}"
                        )
                        logger.info(f"Loss value: {loss.item()}")
                        logger.info("=== END CHECK ===")

                        # Flush để đảm bảo hiển thị
                        import sys

                        sys.stdout.flush()

                    if torch.isnan(loss) or torch.isinf(loss):
                        logger.warning(
                            f"Invalid loss at step {global_step}: {loss.item()}"
                        )
                        continue

                    loss.backward()
                    grad_norm = clip_grad_norm_(model.parameters(), max_grad_norm)
                    gradient_norms.append(grad_norm.item())
                    optimizer.step()

                    # Chỉ step scheduler nếu còn steps
                    try:
                        scheduler.step()
                    except Exception as scheduler_error:
                        logger.warning(f"Scheduler step error: {scheduler_error}")
                        # Tiếp tục training mà không step scheduler
                        pass

                    train_loss += loss.item()
                    train_steps += 1
                    global_step += 1

                    current_lr = optimizer.param_groups[0][
                        "lr"
                    ]  # Lấy LR trực tiếp từ optimizer
                    progress_bar.set_postfix(
                        {
                            "loss": f"{loss.item():.4f}",
                            "avg_loss": f"{train_loss/train_steps:.4f}",
                            "lr": f"{current_lr:.2e}",
                            "step": global_step,
                        }
                    )

                    if global_step % 100 == 0:
                        logger.info(
                            f"🔍 Running debug generation at step {global_step}"
                        )

                        # SỬ DỤNG HÀM DEBUG ĐƠN GIẢN HƠN
                        debug_generation_during_training(
                            model,
                            tokenizer,
                            processor,
                            device,
                            global_step,
                            val_data,
                        )

                        logger.info(
                            f"✅ Debug generation completed at step {global_step}"
                        )

                    if global_step % eval_steps == 0:
                        val_loss = evaluate_model(
                            model, val_dataloader, device, tokenizer
                        )
                        logger.info(f"Step {global_step} - Val Loss: {val_loss:.4f}")
                        if val_loss < best_val_loss:
                            best_val_loss = val_loss
                            save_path = os.path.join(
                                checkpoint_dir, "best_trocr_phobert"
                            )
                            model.save_pretrained(save_path)
                            tokenizer.save_pretrained(save_path)
                            processor.save_pretrained(save_path)
                            logger.info(
                                f"✅ New best model saved! Val Loss: {val_loss:.4f}"
                            )
                        model.train()

                except Exception as e:
                    logger.error(f"Error in training step {global_step}: {e}")
                    continue

            avg_train_loss = (
                train_loss / train_steps if train_steps > 0 else float("inf")
            )
            logger.info(
                f"Epoch {epoch+1} completed - Average train loss: {avg_train_loss:.4f}"
            )

            # Save checkpoint at end of epoch
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch + 1,
                global_step,
                best_val_loss,
                checkpoint_dir,
                epoch + 1,
            )

        final_path = os.path.join(checkpoint_dir, "final_trocr_phobert")
        model.save_pretrained(final_path)
        tokenizer.save_pretrained(final_path)
        processor.save_pretrained(final_path)
        logger.info("=== TRAINING COMPLETED SUCCESSFULLY ===")

        # Analyze gradient statistics
        if gradient_norms:
            avg_grad_norm = np.mean(gradient_norms)
            max_grad_norm = np.max(gradient_norms)
            logger.info(f"📊 FINAL GRADIENT STATISTICS:")
            logger.info(f"  Average gradient norm: {avg_grad_norm:.4f}")
            logger.info(f"  Maximum gradient norm: {max_grad_norm:.4f}")
            logger.info(f"  Gradient norm std: {np.std(gradient_norms):.4f}")
            if avg_grad_norm < 5.0:
                logger.info("✅ Gradient norms look healthy!")
            else:
                logger.warning("⚠️ Consider further gradient stabilization")

        return True

    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback

        logger.error(traceback.format_exc())
        return False


def evaluate_model(model, dataloader, device, tokenizer):
    model.eval()
    total_loss = 0.0
    total_steps = 0

    with torch.no_grad():
        for batch in dataloader:
            try:
                # Skip invalid batches
                if not batch or not isinstance(batch, dict):
                    continue

                pixel_values = batch["pixel_values"].to(device)
                labels = batch["labels"].to(device)
                decoder_input_ids = batch["decoder_input_ids"].to(device)
                decoder_attention_mask = batch["decoder_attention_mask"].to(device)

                # Skip empty batches
                if labels.sum() == 0:
                    continue

                outputs = model(
                    pixel_values=pixel_values,
                    decoder_input_ids=decoder_input_ids,
                    decoder_attention_mask=decoder_attention_mask,
                    labels=labels,
                    return_dict=True,
                )
                loss = outputs.loss
                if not (torch.isnan(loss) or torch.isinf(loss)):
                    total_loss += loss.item()
                    total_steps += 1
            except Exception as e:
                logger.warning(f"Evaluation step failed: {e}")
                continue

    return total_loss / total_steps if total_steps > 0 else float("inf")


if __name__ == "__main__":
    # Resume from latest checkpoint if exists
    checkpoint_dir = "checkpoints_trocr_phobert_v4"
    resume_from_checkpoint = None
    if os.path.exists(checkpoint_dir):
        checkpoints = [
            f
            for f in os.listdir(checkpoint_dir)
            if (f.startswith("checkpoint_step_") or f.startswith("epoch_"))
            and f.endswith(".pt")
        ]
        if checkpoints:
            latest_checkpoint = max(
                checkpoints,
                key=lambda x: int(
                    "".join(filter(str.isdigit, x.split("_")[-1].split(".")[0]))
                ),
            )
            resume_from_checkpoint = os.path.join(checkpoint_dir, latest_checkpoint)
            logger.info(f"Found checkpoint to resume: {resume_from_checkpoint}")

    success = train_optimized_model(
        model_path="fixed_trocr_phobert",
        dataset_path="/home/stackops/Document_OCR_T3/dataset_3.csv",
        tokenizer_path="fixed_trocr_phobert/tokenizer",
        processor_path="fixed_trocr_phobert/processor",
        num_epochs=20,  # Thay đổi từ 12 thành 20
        batch_size=4,
        learning_rate=2e-6,
        max_grad_norm=1.0,
        max_length=128,
        resume_from_checkpoint=resume_from_checkpoint,
    )

    if success:
        logger.info("🎉 Training completed successfully!")
    else:
        logger.error("❌ Training failed!")
