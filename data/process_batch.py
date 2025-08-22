import os
import sys
import re
from pathlib import Path
from synthera_processor_update import SyntheraInvoiceProcessor


def natural_sort_key(filename):
    """
    Tạo key để sắp xếp file theo thứ tự tự nhiên (natural sorting)
    Ví dụ: invoice_1.jpg, invoice_2.jpg, ..., invoice_10.jpg, invoice_11.jpg
    """
    # Tách số từ tên file
    parts = re.split(r"(\d+)", filename.stem.lower())
    # Chuyển các phần số thành int để sắp xếp đúng
    for i in range(len(parts)):
        if parts[i].isdigit():
            parts[i] = int(parts[i])
    return parts


# Các phương pháp sắp xếp khác:


def sort_by_creation_time(file_path):
    """Sắp xếp theo thời gian tạo file"""
    return file_path.stat().st_ctime


def sort_by_modification_time(file_path):
    """Sắp xếp theo thời gian sửa đổi file"""
    return file_path.stat().st_mtime


def sort_by_filename_simple(file_path):
    """Sắp xếp đơn giản theo tên file (alphabetical)"""
    return file_path.name.lower()


def process_invoices(input_dir, output_dir, gemini_api_key):
    processor = SyntheraInvoiceProcessor(gemini_api_key, input_dir, output_dir)

    input_path = Path(input_dir)
    if not input_path.exists():
        print(f"Error: Input directory {input_dir} does not exist!")
        sys.exit(1)

    # Lấy danh sách file ảnh
    image_files = [
        f
        for f in input_path.iterdir()
        if f.is_file() and f.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    # Sắp xếp theo thứ tự tự nhiên (mặc định)
    image_files.sort(key=natural_sort_key)

    # Giới hạn từ ảnh thứ 1 đến ảnh thứ 300
    image_files = image_files[876:1044]

    total_images = len(image_files)
    print(f"Found {total_images} images in {input_dir} (limited to first 300)")

    # In ra thứ tự các file sẽ được xử lý
    print("\nProcessing order:")
    for i, img_file in enumerate(image_files, 1):
        print(f"  {i}. {img_file.name}")
    print()

    for idx, image_file in enumerate(image_files, 1):
        print(f"\nProcessing image {idx}/{total_images}: {image_file.name}")
        try:
            result = processor.process_single_invoice(str(image_file))
            if result:
                print(f"✅ Successfully processed {image_file.name}")
            else:
                print(f"⚠️ Partial success or failure for {image_file.name}")
        except Exception as e:
            print(f"❌ Error processing {image_file.name}: {str(e)}")


if __name__ == "__main__":
    GEMINI_API_KEY = (
        "AIzaSyDumUgZ-wbO8KdkqMga8pK4m20X1AhIr0U"  # Thay bằng API key của bạn
    )
    INPUT_DIR = "/home/stackops/Document_OCR_T3/data/raw_invoices_2"
    OUTPUT_DIR = "/home/stackops/Document_OCR_T3/data/output_2"

    process_invoices(INPUT_DIR, OUTPUT_DIR, GEMINI_API_KEY)
