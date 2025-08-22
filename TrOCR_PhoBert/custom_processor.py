from transformers import TrOCRProcessor
import torch
from PIL import Image, ImageOps
import numpy as np


class CustomTrOCRProcessor(TrOCRProcessor):
    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        target_size=384,
        padding_color=255,
        **kwargs
    ):
        # Xử lý tham số feature_extractor (deprecated) -> image_processor
        if "feature_extractor" in kwargs:
            image_processor = kwargs.pop("feature_extractor")

        super().__init__(image_processor=image_processor, tokenizer=tokenizer, **kwargs)
        self.target_size = target_size
        self.padding_color = padding_color
        self.aspect_ratio_threshold = (
            3.0  # Ngưỡng aspect ratio để quyết định smart resize
        )

    def smart_resize_image(self, image):
        """
        Smart resize image dựa trên aspect ratio với logic sửa lỗi
        - Nếu aspect ratio > threshold: resize theo chiều cao, pad chiều rộng
        - Nếu aspect ratio < 1/threshold: resize theo chiều rộng, pad chiều cao
        - Ngược lại: resize bình thường
        """
        if isinstance(image, np.ndarray):
            height, width = image.shape[:2]
        elif hasattr(image, "size"):  # PIL Image
            width, height = image.size
        else:
            # Fallback to normal resize
            return image

        aspect_ratio = width / height

        # Smart resize logic
        if aspect_ratio > self.aspect_ratio_threshold:
            # Wide image (text ngang) - resize theo height, pad width
            new_height = self.target_size
            new_width = int(width * (new_height / height))

            # Đảm bảo new_width không quá nhỏ
            new_width = max(new_width, 1)

            if isinstance(image, np.ndarray):
                # Resize using numpy/cv2 style
                import cv2

                resized = cv2.resize(image, (new_width, new_height))

                # Tạo canvas với target_size
                if len(resized.shape) == 3:
                    canvas = np.full(
                        (self.target_size, self.target_size, resized.shape[2]),
                        self.padding_color,
                        dtype=resized.dtype,
                    )
                else:
                    canvas = np.full(
                        (self.target_size, self.target_size),
                        self.padding_color,
                        dtype=resized.dtype,
                    )

                # Tính vị trí để center image
                if new_width <= self.target_size:
                    # Pad width
                    start_x = (self.target_size - new_width) // 2
                    canvas[:new_height, start_x : start_x + new_width] = resized
                else:
                    # Crop width từ center
                    start_crop = (new_width - self.target_size) // 2
                    canvas[:new_height, :] = resized[
                        :, start_crop : start_crop + self.target_size
                    ]

                return canvas

            else:  # PIL Image
                resized = image.resize(
                    (new_width, new_height), Image.Resampling.LANCZOS
                )

                # Tạo canvas với target_size
                canvas = Image.new(
                    resized.mode,
                    (self.target_size, self.target_size),
                    color=self.padding_color,
                )

                if new_width <= self.target_size:
                    # Pad width - center horizontally
                    start_x = (self.target_size - new_width) // 2
                    canvas.paste(resized, (start_x, 0))
                else:
                    # Crop width từ center
                    start_crop = (new_width - self.target_size) // 2
                    cropped = resized.crop(
                        (start_crop, 0, start_crop + self.target_size, new_height)
                    )
                    canvas.paste(cropped, (0, 0))

                return canvas

        elif aspect_ratio < (1.0 / self.aspect_ratio_threshold):
            # Tall image (text dọc) - resize theo width, pad height
            new_width = self.target_size
            new_height = int(height * (new_width / width))

            # Đảm bảo new_height không quá nhỏ
            new_height = max(new_height, 1)

            if isinstance(image, np.ndarray):
                import cv2

                resized = cv2.resize(image, (new_width, new_height))

                # Tạo canvas với target_size
                if len(resized.shape) == 3:
                    canvas = np.full(
                        (self.target_size, self.target_size, resized.shape[2]),
                        self.padding_color,
                        dtype=resized.dtype,
                    )
                else:
                    canvas = np.full(
                        (self.target_size, self.target_size),
                        self.padding_color,
                        dtype=resized.dtype,
                    )

                # Tính vị trí để center image
                if new_height <= self.target_size:
                    # Pad height
                    start_y = (self.target_size - new_height) // 2
                    canvas[start_y : start_y + new_height, :new_width] = resized
                else:
                    # Crop height từ center
                    start_crop = (new_height - self.target_size) // 2
                    canvas[:, :new_width] = resized[
                        start_crop : start_crop + self.target_size, :
                    ]

                return canvas

            else:  # PIL Image
                resized = image.resize(
                    (new_width, new_height), Image.Resampling.LANCZOS
                )

                # Tạo canvas với target_size
                canvas = Image.new(
                    resized.mode,
                    (self.target_size, self.target_size),
                    color=self.padding_color,
                )

                if new_height <= self.target_size:
                    # Pad height - center vertically
                    start_y = (self.target_size - new_height) // 2
                    canvas.paste(resized, (0, start_y))
                else:
                    # Crop height từ center
                    start_crop = (new_height - self.target_size) // 2
                    cropped = resized.crop(
                        (0, start_crop, new_width, start_crop + self.target_size)
                    )
                    canvas.paste(cropped, (0, 0))

                return canvas

        else:
            # Normal aspect ratio - resize thông thường
            if isinstance(image, np.ndarray):
                import cv2

                return cv2.resize(image, (self.target_size, self.target_size))
            else:  # PIL Image
                return image.resize(
                    (self.target_size, self.target_size), Image.Resampling.LANCZOS
                )

    def __call__(self, images=None, text=None, **kwargs):
        """Override __call__ để thêm smart resize"""

        if images is not None:
            # Áp dụng smart resize cho images
            if isinstance(images, (list, tuple)):
                images = [self.smart_resize_image(img) for img in images]
            else:
                images = self.smart_resize_image(images)

        # Gọi parent __call__ với images đã được resize
        return super().__call__(images=images, text=text, **kwargs)
