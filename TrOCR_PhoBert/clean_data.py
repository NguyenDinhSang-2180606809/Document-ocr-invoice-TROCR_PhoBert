import os
import csv
import logging
from PIL import Image
from pathlib import Path
import shutil

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def validate_image(image_path):
    """Kiểm tra xem file ảnh có hợp lệ không"""
    try:
        if not os.path.exists(image_path):
            return False, "File not found"

        # Kiểm tra file size
        if os.path.getsize(image_path) == 0:
            return False, "Empty file"

        # Thử mở và validate ảnh
        with Image.open(image_path) as img:
            # Kiểm tra kích thước
            if img.size[0] == 0 or img.size[1] == 0:
                return False, "Invalid image dimensions"

            # Kiểm tra format
            if img.format not in ["PNG", "JPEG", "JPG", "BMP", "GIF"]:
                return False, f"Unsupported format: {img.format}"

            # Kiểm tra mode
            if img.mode not in ["RGB", "RGBA", "L", "P"]:
                return False, f"Unsupported mode: {img.mode}"

        return True, "Valid"

    except Exception as e:
        return False, f"Error: {str(e)}"


def validate_text(text):
    """Kiểm tra và làm sạch text"""
    if not text:
        return False, "Empty text"

    # Loại bỏ khoảng trắng thừa
    text = text.strip()

    if not text:
        return False, "Empty text after strip"

    # Kiểm tra độ dài
    if len(text) < 1:
        return False, "Text too short"

    if len(text) > 500:  # Giới hạn độ dài
        text = text[:500]
        logger.warning(f"Text truncated to 500 characters: {text[:50]}...")

    # Loại bỏ các ký tự đặc biệt có thể gây lỗi
    text = text.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    text = " ".join(text.split())  # Normalize whitespace

    return True, text


def clean_dataset(input_csv_path, output_csv_path):
    """
    Làm sạch dataset CSV

    Args:
        input_csv_path: Đường dẫn đến file CSV gốc
        output_csv_path: Đường dẫn đến file CSV output
    """
    logger.info(f"Starting dataset cleaning...")
    logger.info(f"Input CSV: {input_csv_path}")
    logger.info(f"Output CSV: {output_csv_path}")

    if not os.path.exists(input_csv_path):
        logger.error(f"Input file not found: {input_csv_path}")
        return False

    # Tạo thư mục output nếu chưa tồn tại
    output_dir = os.path.dirname(output_csv_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Created output directory: {output_dir}")

    valid_samples = []
    invalid_samples = []

    # Đọc file CSV gốc
    with open(input_csv_path, "r", encoding="utf-8") as f:
        csv_reader = csv.reader(f)

        for row_idx, row in enumerate(csv_reader):
            try:
                # Skip empty rows
                if not row or len(row) < 2:
                    invalid_samples.append(
                        {
                            "row": row_idx + 1,
                            "reason": "Empty row or insufficient columns",
                            "data": row,
                        }
                    )
                    continue

                # Lấy image path và text từ format gốc
                image_path = row[0].strip()
                text = row[1].strip().strip('"')  # Loại bỏ dấu ngoặc kép

                # Validate image path
                if not image_path:
                    invalid_samples.append(
                        {"row": row_idx + 1, "reason": "Empty image path", "data": row}
                    )
                    continue

                # Chuyển đổi đường dẫn tương đối thành tuyệt đối
                if not os.path.isabs(image_path):
                    csv_dir = os.path.dirname(input_csv_path)
                    image_path = os.path.join(csv_dir, image_path)

                # Validate image
                is_valid_image, image_error = validate_image(image_path)
                if not is_valid_image:
                    invalid_samples.append(
                        {
                            "row": row_idx + 1,
                            "reason": f"Invalid image: {image_error}",
                            "data": row,
                        }
                    )
                    continue

                # Validate text
                is_valid_text, processed_text = validate_text(text)
                if not is_valid_text:
                    invalid_samples.append(
                        {
                            "row": row_idx + 1,
                            "reason": f"Invalid text: {processed_text}",
                            "data": row,
                        }
                    )
                    continue

                # Thêm vào danh sách hợp lệ
                valid_samples.append({"image_path": image_path, "text": processed_text})

                if len(valid_samples) % 1000 == 0:
                    logger.info(f"Processed {len(valid_samples)} valid samples...")

            except Exception as e:
                invalid_samples.append(
                    {
                        "row": row_idx + 1,
                        "reason": f"Processing error: {str(e)}",
                        "data": row,
                    }
                )
                continue

    # Ghi file CSV mới
    logger.info(f"Writing cleaned dataset to: {output_csv_path}")
    with open(output_csv_path, "w", encoding="utf-8", newline="") as f:
        for sample in valid_samples:
            # Escape text để tránh lỗi CSV
            escaped_text = sample["text"].replace('"', '""')
            f.write(f'{sample["image_path"]},"{escaped_text}"\n')

    # Ghi log thống kê
    logger.info("=== DATASET CLEANING COMPLETED ===")
    logger.info(f"Total rows processed: {len(valid_samples) + len(invalid_samples)}")
    logger.info(f"Valid samples: {len(valid_samples)}")
    logger.info(f"Invalid samples: {len(invalid_samples)}")
    logger.info(
        f"Success rate: {len(valid_samples) / (len(valid_samples) + len(invalid_samples)) * 100:.2f}%"
    )

    # Ghi log chi tiết các lỗi
    if invalid_samples:
        logger.info("\n=== INVALID SAMPLES SUMMARY ===")
        error_counts = {}
        for sample in invalid_samples:
            reason = sample["reason"]
            if reason not in error_counts:
                error_counts[reason] = 0
            error_counts[reason] += 1

        for reason, count in sorted(
            error_counts.items(), key=lambda x: x[1], reverse=True
        ):
            logger.info(f"{reason}: {count} samples")

        # Ghi chi tiết 10 lỗi đầu tiên
        logger.info("\n=== FIRST 10 INVALID SAMPLES ===")
        for i, sample in enumerate(invalid_samples[:10]):
            logger.info(f"Row {sample['row']}: {sample['reason']}")
            logger.info(f"  Data: {sample['data']}")

    return len(valid_samples) > 0


def main():
    """Hàm main để chạy script"""

    # Cấu hình đường dẫn
    input_csv_path = "/home/stackops/Document_OCR_T3/data/output_2/final_dataset.csv"
    output_csv_path = "/home/stackops/Document_OCR_T3/dataset_2.csv"

    # Kiểm tra file input
    if not os.path.exists(input_csv_path):
        logger.error(f"Input file not found: {input_csv_path}")
        logger.info("Please update the input_csv_path in the script")
        return

    # Thực hiện cleaning
    success = clean_dataset(input_csv_path, output_csv_path)

    if success:
        logger.info("✅ Dataset cleaning completed successfully!")
        logger.info(f"Cleaned dataset saved to: {output_csv_path}")

        # Hiển thị một số sample đầu tiên
        logger.info("\n=== FIRST 5 SAMPLES FROM CLEANED DATASET ===")
        with open(output_csv_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i < 5:
                    parts = line.strip().split(",", 1)
                    if len(parts) >= 2:
                        image_path = parts[0]
                        text = parts[1].strip('"')
                        logger.info(f"Sample {i+1}:")
                        logger.info(f"  Image: {os.path.basename(image_path)}")
                        logger.info(
                            f"  Text: {text[:50]}{'...' if len(text) > 50 else ''}"
                        )
                else:
                    break
    else:
        logger.error("❌ Dataset cleaning failed!")


if __name__ == "__main__":
    main()
