import os
import logging
from PIL import Image
from sklearn.model_selection import train_test_split

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_csv_data(csv_path):
    """Load and validate CSV data - Y hệt logic trong code training"""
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


def save_csv_data(data, output_path):
    """Save data to CSV file"""
    with open(output_path, "w", encoding="utf-8") as f:
        for item in data:
            # Escape quotes in text if needed
            text = item["text"].replace('"', '""')
            f.write(f'{item["image_path"]},"{text}"\n')
    logger.info(f"Saved {len(data)} samples to {output_path}")


def split_dataset(input_csv_path, output_dir="dataset_split", random_state=42):
    """
    Chia dataset thành train (80%), validation (10%), và test (10%)

    Args:
        input_csv_path: Đường dẫn đến file CSV gốc
        output_dir: Thư mục để lưu các file train/val/test
        random_state: Seed cho random (42 để trùng với code training)
    """
    logger.info("=== SPLITTING DATASET INTO TRAIN/VAL/TEST ===")

    # Load data với logic y hệt code training
    raw_data = load_csv_data(input_csv_path)

    if len(raw_data) == 0:
        logger.error("❌ No valid samples in dataset!")
        return False

    # First split: 80% train, 20% temp
    train_data, temp_data = train_test_split(
        raw_data, test_size=0.2, random_state=random_state
    )

    # Second split: 10% validation, 10% test from the 20% temp
    val_data, test_data = train_test_split(
        temp_data, test_size=0.5, random_state=random_state
    )

    logger.info(
        f"Train samples: {len(train_data)} ({len(train_data)/len(raw_data)*100:.1f}%)"
    )
    logger.info(
        f"Val samples: {len(val_data)} ({len(val_data)/len(raw_data)*100:.1f}%)"
    )
    logger.info(
        f"Test samples: {len(test_data)} ({len(test_data)/len(raw_data)*100:.1f}%)"
    )

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Save train, validation, and test sets
    train_csv_path = os.path.join(output_dir, "train.csv")
    val_csv_path = os.path.join(output_dir, "val.csv")
    test_csv_path = os.path.join(output_dir, "test.csv")

    save_csv_data(train_data, train_csv_path)
    save_csv_data(val_data, val_csv_path)
    save_csv_data(test_data, test_csv_path)

    logger.info(f"✅ Dataset split completed!")
    logger.info(f"Train CSV: {train_csv_path}")
    logger.info(f"Val CSV: {val_csv_path}")
    logger.info(f"Test CSV: {test_csv_path}")

    return True


if __name__ == "__main__":
    # Cấu hình paths
    input_csv = "/home/stackops/Document_OCR_T3/dataset_2.csv"
    output_directory = "/home/stackops/Document_OCR_T3/data/output_2/dataset_split"

    # Chạy split dataset
    success = split_dataset(
        input_csv_path=input_csv,
        output_dir=output_directory,
        random_state=42,  # Seed y hệt code training
    )

    if success:
        logger.info("🎉 Dataset split successfully!")
    else:
        logger.error("❌ Dataset split failed!")
