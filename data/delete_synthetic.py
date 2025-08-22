#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script để xóa tất cả các file (ảnh, CSV, JSON) có tên bắt đầu bằng 'synthetic_'
trong thư mục /home/stackops/Document_OCR_T3/data/output_2/bbox_images
"""

import os
import glob
import logging


def setup_logging():
    """Thiết lập logging để theo dõi quá trình xóa"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler("delete_synthetic_log.txt"),
            logging.StreamHandler(),
        ],
    )


def delete_synthetic_files(directory_path):
    """
    Xóa tất cả các file (ảnh, CSV, JSON) có tên bắt đầu bằng 'synthetic_' trong thư mục

    Args:
        directory_path (str): Đường dẫn tới thư mục chứa file
    """
    # Kiểm tra xem thư mục có tồn tại không
    if not os.path.exists(directory_path):
        logging.error(f"Thư mục không tồn tại: {directory_path}")
        return

    # Các định dạng file cần xóa
    file_extensions = [
        # Ảnh
        "*.jpg",
        "*.jpeg",
        "*.png",
        "*.bmp",
        "*.gif",
        "*.tiff",
        "*.webp",
        # CSV và JSON
        "*.csv",
        "*.json",
    ]

    deleted_count = 0
    error_count = 0

    logging.info(f"Bắt đầu tìm kiếm file synthetic trong: {directory_path}")

    # Tìm tất cả các file bắt đầu bằng 'synthetic_'
    for extension in file_extensions:
        pattern = os.path.join(directory_path, f"synthetic_{extension}")
        synthetic_files = glob.glob(pattern)

        for file_path in synthetic_files:
            try:
                # Xóa file
                os.remove(file_path)
                logging.info(f"Đã xóa: {os.path.basename(file_path)}")
                deleted_count += 1

            except Exception as e:
                logging.error(f"Lỗi khi xóa {file_path}: {str(e)}")
                error_count += 1

    # Tóm tắt kết quả
    logging.info(f"\n=== KẾT QUẢ ===")
    logging.info(f"Số file đã xóa: {deleted_count}")
    logging.info(f"Số lỗi: {error_count}")

    if deleted_count == 0:
        logging.info("Không tìm thấy file nào có tên bắt đầu bằng 'synthetic_'")


def main():
    """Hàm chính"""
    setup_logging()

    # Đường dẫn tới thư mục chứa ảnh
    target_directory = "/home/stackops/Document_OCR_T3/data/synthetic_invoices_v2"

    # Xác nhận trước khi xóa
    print(
        f"Bạn có chắc chắn muốn xóa tất cả file (ảnh, CSV, JSON) bắt đầu bằng 'synthetic_' trong:"
    )
    print(f"{target_directory}")

    confirm = input("Nhập 'yes' để xác nhận: ").strip().lower()

    if confirm == "yes":
        delete_synthetic_files(target_directory)
        print("\nHoàn tất! Kiểm tra file 'delete_synthetic_log.txt' để xem chi tiết.")
    else:
        print("Hủy bỏ thao tác xóa.")


if __name__ == "__main__":
    main()
