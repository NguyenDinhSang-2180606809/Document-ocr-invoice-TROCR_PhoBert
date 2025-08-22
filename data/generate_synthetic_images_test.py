import json
import random
import logging
import sys
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import google.generativeai as genai

try:
    from synthera_processor_update import SyntheraInvoiceProcessor
except ImportError as e:
    print(f"ERROR: Failed to import SyntheraInvoiceProcessor: {e}")
    sys.exit(1)

# Constants
GEMINI_API_KEY = "AIzaSyDumUgZ-wbO8KdkqMga8pK4m20X1AhIr0U"
INPUT_DIR = Path("/home/stackops/Document_OCR_T3/data/raw_invoices")
OUTPUT_DIR = Path("/home/stackops/Document_OCR_T3/data/synthetic_invoices")
CSV_DIR = Path("/home/stackops/Document_OCR_T3/data/output/distilled_data")
LAYOUT_DIR = Path("/home/stackops/Document_OCR_T3/data/output/layout_data")
FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/arial.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/times.ttf",
    "/usr/share/fonts/truetype/roboto/Roboto-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
]
CACHE_PATH = Path("/home/stackops/Document_OCR_T3/data/gemini_content_cache.json")
NUM_SAMPLES = 50
NUM_INVOICES = 400
NUM_SUPERMARKET_COMPANIES = 25
NUM_CAFE_COMPANIES = 20
NUM_SUPERMARKET_PRODUCTS = 30
NUM_CAFE_PRODUCTS = 25

# Logging setup
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
file_handler = logging.FileHandler("synthetic_generator.log", mode="a")
file_handler.setFormatter(
    logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
)
logger.addHandler(file_handler)
stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setLevel(logging.WARNING)
stream_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
logger.addHandler(stream_handler)


class SyntheticInvoiceGenerator:
    """Generates synthetic invoices based on real invoice data for OCR dataset creation."""

    def __init__(
        self,
        input_dir: Path,
        output_dir: Path,
        csv_dir: Path,
        layout_dir: Path,
        gemini_api_key: str,
    ):
        """Initialize the synthetic invoice generator."""
        logger.info("Initializing SyntheticInvoiceGenerator")
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.csv_dir = csv_dir
        self.layout_dir = layout_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fonts = []
        for font_path in FONT_PATHS:
            try:
                logger.debug(f"Attempting to load font from: {font_path}")
                font = ImageFont.truetype(font_path, size=20)
                self.fonts.append(font)
                logger.info(f"Successfully loaded font from: {font_path}")
            except Exception as e:
                logger.error(f"Failed to load font from {font_path}: {str(e)}")
        if not self.fonts:
            logger.error("No fonts loaded successfully. Check FONT_PATHS in constants.")
            raise RuntimeError("No fonts loaded successfully. Check log for details.")
        genai.configure(api_key=gemini_api_key)
        self.gemini_model = genai.GenerativeModel("gemini-2.0-flash")
        self.processor = SyntheraInvoiceProcessor(
            gemini_api_key=gemini_api_key,
            input_dir=str(input_dir),
            output_dir=str(output_dir.parent / "output"),
            use_easyocr=False,
        )
        self.cached_gemini_content = None

        for d in [input_dir, csv_dir, layout_dir]:
            if not d.exists():
                logger.error(f"Directory not found: {d}")
                raise FileNotFoundError(f"Directory not found: {d}")

    def analyze_existing_data(self, num_samples: int = NUM_SAMPLES) -> List[Dict]:
        """Analyze random real invoices to create layout templates."""
        logger.info(f"Analyzing {num_samples} random invoices")
        print(f"🔍 Analyzing {num_samples} random invoices...")
        json_files = list(self.layout_dir.glob("*.json"))
        csv_files = list(self.csv_dir.glob("*.csv"))
        logger.info(f"Found {len(json_files)} JSON files in {self.layout_dir}")
        logger.info(f"Found {len(csv_files)} CSV files in {self.csv_dir}")
        if len(json_files) < num_samples:
            logger.error(
                f"Not enough JSON files: found {len(json_files)}, need {num_samples}"
            )
            raise ValueError(
                f"Not enough JSON files: found {len(json_files)}, need {num_samples}"
            )

        selected_jsons = random.sample(json_files, num_samples)
        templates = []
        for json_file in selected_jsons:
            try:
                image_name = json_file.stem.replace("_layout", "")
                csv_file = self.csv_dir / f"{image_name}_dataset.csv"
                logger.debug(f"Checking CSV: {csv_file}")
                if not csv_file.exists():
                    logger.warning(f"Missing CSV data for {image_name}: {csv_file}")
                    continue

                logger.debug(f"Reading JSON: {json_file}")
                with open(json_file, "r", encoding="utf-8") as f:
                    layout_data = json.load(f)

                logger.debug(f"Reading CSV: {csv_file}")
                df = pd.read_csv(csv_file)

                img_path = layout_data.get("image_path")
                logger.debug(f"Opening image: {img_path}")
                if not img_path or not Path(img_path).exists():
                    logger.warning(f"Image not found or invalid path: {img_path}")
                    continue
                image = Image.open(img_path)
                if image.size == (0, 0) or None in image.size:
                    logger.warning(f"Invalid image size for {img_path}: {image.size}")
                    continue

                regions = layout_data.get("layout_regions", [])
                if not regions:
                    logger.warning(f"No layout regions found in {json_file}")
                    continue
                region_types = [r["type"] for r in regions]
                bboxes_per_region = {}
                for region in regions:
                    region_bbox = tuple(region["bbox"])
                    count = len(
                        [
                            row
                            for _, row in df.iterrows()
                            if self._is_bbox_inside(
                                json.loads(row["bbox"]), region_bbox
                            )
                        ]
                    )
                    bboxes_per_region[region["type"]] = count

                template = {
                    "image_size": image.size,
                    "regions": region_types,
                    "bboxes_per_region": bboxes_per_region,
                    "text_samples": df["transcription"].tolist(),
                }
                templates.append(template)
                logger.debug(f"Created template for {image_name}: {template}")
            except Exception as e:
                logger.warning(f"Failed to analyze {json_file}: {str(e)}")
                continue

        if not templates:
            logger.error(
                "No templates created. Check CSV, JSON, and image files in layout_data, distilled_data, and raw_invoices."
            )
            raise RuntimeError(
                "No templates created. Check synthetic_generator.log for details."
            )

        logger.info(f"Created {len(templates)} templates")
        print(f"✅ Created {len(templates)} templates")
        return templates

    def _is_bbox_inside(
        self, bbox: List[int], region_bbox: Tuple[int, int, int, int]
    ) -> bool:
        """Check if a bbox is inside a region bbox."""
        x1, y1, x2, y2 = bbox
        rx1, ry1, rx2, ry2 = region_bbox
        return rx1 <= (x1 + x2) / 2 <= rx2 and ry1 <= (y1 + y2) / 2 <= ry2

    def _get_or_load_gemini_content(self, text_samples: List[str]) -> Dict:
        """Get cached content or generate new content with Gemini API."""
        if self.cached_gemini_content is not None:
            return self.cached_gemini_content

        if CACHE_PATH.exists():
            try:
                with open(CACHE_PATH, "r", encoding="utf-8") as f:
                    content = json.load(f)
                    if (
                        isinstance(content.get("supermarket_companies"), list)
                        and isinstance(content.get("cafe_companies"), list)
                        and isinstance(content.get("supermarket_products"), list)
                        and isinstance(content.get("cafe_products"), list)
                        and len(content["supermarket_companies"])
                        >= NUM_SUPERMARKET_COMPANIES
                        and len(content["cafe_companies"]) >= NUM_CAFE_COMPANIES
                        and len(content["supermarket_products"])
                        >= NUM_SUPERMARKET_PRODUCTS
                        and len(content["cafe_products"]) >= NUM_CAFE_PRODUCTS
                    ):
                        logger.info("Loaded cached Gemini content")
                        self.cached_gemini_content = content
                        return content
            except Exception as e:
                logger.warning(f"Failed to load cache: {e}")

        logger.info("Generating new content with Gemini API")
        content = self._get_gemini_content(text_samples)
        self.cached_gemini_content = content
        return content

    def _get_gemini_content(self, text_samples: List[str]) -> Dict:
        """Generate company names and products using Gemini API."""
        logger.info("Generating content with Gemini API")
        company_samples = [
            s
            for s in text_samples
            if any(
                kw in s
                for kw in [
                    "Công ty",
                    "TNHH",
                    "CP",
                    "Siêu thị",
                    "Cà phê",
                    "Coffee",
                    "Mart",
                    "Shop",
                ]
            )
        ]
        product_samples = [
            s
            for s in text_samples
            if any(
                kw in s
                for kw in [
                    "Bút",
                    "Sổ",
                    "Máy",
                    "Giấy",
                    "Số lượng",
                    "Đơn giá",
                    "Cà phê",
                    "Nước",
                    "Bánh",
                    "Kẹo",
                ]
            )
        ]
        all_samples = text_samples[:50]

        prompt = f"""
Bạn là một chuyên gia tạo dữ liệu tổng hợp cho hóa đơn tiếng Việt. Dựa trên các mẫu văn bản từ hóa đơn thật dưới đây, hãy tạo:

1. **Danh sách {NUM_SUPERMARKET_COMPANIES} tên siêu thị/cửa hàng tạp hóa**:
   - Ví dụ: "Siêu thị Coopmart", "Cửa hàng tạp hóa Phương Nam", "Siêu thị Mini Mart", "Cửa hàng Bách Hóa Xanh"
   - Tên phải thể hiện rõ là siêu thị hoặc cửa hàng bán lẻ

2. **Danh sách {NUM_CAFE_COMPANIES} tên quán cà phê**:
   - Ví dụ: "Quán cà phê Hồng Hà", "Coffee House Sài Gòn", "Cà phê Trung Nguyên", "Highlands Coffee"
   - Tên phải thể hiện rõ là quán cà phê hoặc coffee shop

3. **Danh sách {NUM_SUPERMARKET_PRODUCTS} sản phẩm siêu thị**:
   - Mỗi sản phẩm bao gồm: [tên sản phẩm, giá (VNĐ), số lượng tối đa]
   - Sản phẩm phải là hàng hóa thường có trong siêu thị: thực phẩm, đồ uống, đồ gia dụng, mỹ phẩm
   - Giá từ 5,000đ - 150,000đ (tránh số quá dài)
   - Ví dụ: ["Nước suối Lavie 500ml", 8000, 50], ["Bánh mì sandwich", 25000, 20]

4. **Danh sách {NUM_CAFE_PRODUCTS} sản phẩm quán cà phê**:
   - Mỗi sản phẩm bao gồm: [tên sản phẩm, giá (VNĐ), số lượng tối đa]
   - Sản phẩm phải là đồ uống, bánh ngọt, snack thường có trong quán cà phê
   - Giá từ 15,000đ - 80,000đ (tránh số quá dài)
   - Ví dụ: ["Cà phê đen đá", 18000, 30], ["Bánh tiramisu", 45000, 15]

**Mẫu văn bản từ hóa đơn thật**:
{all_samples}

**Yêu cầu quan trọng**:
- Tên công ty và sản phẩm phải phù hợp với nhau (siêu thị bán hàng siêu thị, cà phê bán đồ uống)
- Giá cả phải hợp lý, tránh số quá dài gây lỗi format
- Sử dụng tiếng Việt có dấu
- Không trùng lặp tên

**Trả về định dạng JSON**:
```json
{{
  "supermarket_companies": ["Siêu thị ABC", "Cửa hàng XYZ", ...],
  "cafe_companies": ["Quán cà phê DEF", "Coffee House GHI", ...],
  "supermarket_products": [
    ["Nước suối Lavie 500ml", 8000, 50],
    ["Bánh mì sandwich", 25000, 20],
    ...
  ],
  "cafe_products": [
    ["Cà phê đen đá", 18000, 30],
    ["Bánh tiramisu", 45000, 15],
    ...
  ]
}}
```
"""
        try:
            response = self.gemini_model.generate_content(prompt)
            content = json.loads(response.text.strip("```json\n").strip("\n```"))

            required_keys = [
                "supermarket_companies",
                "cafe_companies",
                "supermarket_products",
                "cafe_products",
            ]
            for key in required_keys:
                if not isinstance(content.get(key), list):
                    raise ValueError(
                        f"Invalid content structure: missing or invalid {key}"
                    )

            with open(CACHE_PATH, "w", encoding="utf-8") as f:
                json.dump(content, f, ensure_ascii=False, indent=2)
            logger.info("Successfully generated and cached Gemini content")
            return content
        except Exception as e:
            logger.error(f"Failed to generate Gemini content: {e}")
            raise RuntimeError(
                "Gemini API failed to generate required content. Please check your API key or network connection."
            )

    def _determine_business_type(self, company_name: str) -> str:
        """Determine if a company is a supermarket or cafe based on its name."""
        cafe_keywords = ["cà phê", "coffee", "cafe", "quán"]
        supermarket_keywords = ["siêu thị", "cửa hàng", "mart", "shop", "bách hóa"]

        company_lower = company_name.lower()

        if any(keyword in company_lower for keyword in cafe_keywords):
            return "cafe"

        if any(keyword in company_lower for keyword in supermarket_keywords):
            return "supermarket"

        return "supermarket"

    def generate_text_content(self, text_samples: List[str]) -> Dict:
        """Generate text content for a synthetic invoice."""
        gemini_content = self._get_or_load_gemini_content(text_samples)
        business_type = random.choice(["supermarket", "cafe"])

        if business_type == "cafe":
            company_names = gemini_content["cafe_companies"]
            products = gemini_content["cafe_products"]
        else:
            company_names = gemini_content["supermarket_companies"]
            products = gemini_content["supermarket_products"]

        valid_text_samples = [
            s for s in text_samples if isinstance(s, str) and pd.notna(s)
        ]

        if business_type == "cafe":
            address_samples = [
                "Địa chỉ: 123 Nguyễn Huệ, Quận 1, TP.HCM",
                "Địa chỉ: 456 Lê Lợi, Quận 3, TP.HCM",
                "Địa chỉ: 789 Trần Hưng Đạo, Quận 5, TP.HCM",
            ]
        else:
            address_samples = [
                "Địa chỉ: 234 Nguyễn Thị Minh Khai, Quận 1, TP.HCM",
                "Địa chỉ: 567 Võ Văn Tần, Quận 3, TP.HCM",
                "Địa chỉ: 890 Cách Mạng Tháng 8, Quận 10, TP.HCM",
            ]

        if any("Địa chỉ" in s for s in valid_text_samples):
            address_samples.extend([s for s in valid_text_samples if "Địa chỉ" in s])

        selected_company = random.choice(company_names)

        header = {
            "company": selected_company,
            "address": random.choice(address_samples),
            "tax_code": f"MST: {random.randint(1000000000, 9999999999)}",
            "invoice_no": f"Số HĐ: {random.randint(1000, 9999):04d}",
            "date": f"Ngày: {random.randint(1, 28):02d}/{random.randint(1, 12):02d}/2025",
        }

        table = []
        max_items = 6 if business_type == "supermarket" else 3
        num_items = random.randint(2, max_items)

        random.shuffle(products)
        selected_products = products[:num_items]

        for prod, price, max_qty in selected_products:
            qty = random.randint(1, min(max_qty, 5))
            if random.random() < 0.2:
                prod = prod[: random.randint(15, 25)] if len(prod) > 15 else prod
            table.append(
                {
                    "name": prod[:35],
                    "quantity": qty,
                    "price": price,
                    "total": qty * price,
                }
            )

        if business_type == "cafe":
            note_samples = [
                "Cảm ơn quý khách! Hẹn gặp lại!",
                "Chúc quý khách ngon miệng!",
                "Cảm ơn và hẹn gặp lại!",
            ]
        else:
            note_samples = [
                "Cảm ơn quý khách đã mua hàng!",
                "Chúc quý khách một ngày tốt lành!",
                "Cảm ơn và hẹn gặp lại!",
            ]

        if any("Cảm ơn" in s or "Ghi chú" in s for s in valid_text_samples):
            note_samples.extend(
                [s for s in valid_text_samples if "Cảm ơn" in s or "Ghi chú" in s]
            )

        footer = {
            "subtotal": sum(item["total"] for item in table),
            "tax": int(sum(item["total"] for item in table) * 0.1),
            "total_amount": int(sum(item["total"] for item in table) * 1.1),
            "note": random.choice(note_samples),
        }

        return {
            "header": header,
            "table": table,
            "footer": footer,
            "business_type": business_type,
        }

    def apply_image_effects(self, image: Image.Image) -> Image.Image:
        """Apply random effects to the image (blur, noise, rotation, uneven lighting)."""
        padding = 50
        padded_image = Image.new(
            "RGB", (image.width + 2 * padding, image.height + 2 * padding), "white"
        )
        padded_image.paste(image, (padding, padding))
        image = padded_image

        if random.random() < 0.5:
            radius = random.uniform(0.5, 1.5)
            image = image.filter(ImageFilter.GaussianBlur(radius=radius))

        if random.random() < 0.3:
            img_array = np.array(image)
            noise = np.random.normal(0, 10, img_array.shape)
            img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
            image = Image.fromarray(img_array)

        if random.random() < 0.5:
            angle = random.uniform(-5, 5)
            image = image.rotate(angle, expand=True, fillcolor="white")

        if random.random() < 0.5:
            img_array = np.array(image)
            lighting = np.random.uniform(0.8, 1.2, img_array.shape)
            img_array = np.clip(img_array * lighting, 0, 255).astype(np.uint8)
            image = Image.fromarray(img_array)

        image = image.crop(
            (padding, padding, image.width - padding, image.height - padding)
        )

        return image

    def generate_synthetic_invoice(
        self, template: Dict, invoice_id: str
    ) -> Tuple[str, List[Dict]]:
        """Generate a synthetic invoice image and its bboxes with overflow prevention and effects."""
        logger.info(f"Generating synthetic invoice {invoice_id}")
        width, height = template["image_size"]
        base_height = max(height, 1200)
        additional_height = max(0, len(template["text_samples"]) * 40 + 300)
        base_width = max(width, 800)
        width = base_width + 100
        height = base_height + additional_height
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        text_content = self.generate_text_content(template["text_samples"])
        bboxes = []
        y_offset = 50
        margin = 60
        max_height = height - 150

        font_size = random.randint(18, 22)
        selected_font = random.choice(self.fonts)
        line_spacing = random.randint(25, 30)  # Tăng khoảng cách giữa các dòng

        if "SectionHeader" in template["regions"]:
            company_text = text_content["header"]["company"]
            bbox = draw.textbbox((margin, y_offset), company_text, font=selected_font)
            draw.text(
                (margin, y_offset), company_text, font=selected_font, fill="black"
            )
            bboxes.append(
                {"bbox": list(bbox), "text": company_text, "region": "SectionHeader"}
            )
            y_offset += bbox[3] - bbox[1] + line_spacing

            for key, value in list(text_content["header"].items())[1:]:
                if key == "business_type":
                    continue
                text = f"{key.capitalize()}: {value}"
                bbox = draw.textbbox((margin, y_offset), text, font=selected_font)
                if y_offset + (bbox[3] - bbox[1]) > max_height:
                    logger.warning(
                        f"Header overflow detected for {invoice_id}, truncating"
                    )
                    break
                draw.text((margin, y_offset), text, font=selected_font, fill="black")
                bboxes.append(
                    {"bbox": list(bbox), "text": text, "region": "SectionHeader"}
                )
                y_offset += bbox[3] - bbox[1] + line_spacing

        if "Table" in template["regions"]:
            y_offset += 30
            headers = ["Tên hàng hóa", "SL", "Đơn giá", "Thành tiền"]
            col_widths = [350, 80, 120, 150]
            x_positions = [margin]
            for i in range(1, len(col_widths)):
                x_positions.append(x_positions[i - 1] + col_widths[i - 1])

            for i, header in enumerate(headers):
                bbox = draw.textbbox(
                    (x_positions[i], y_offset), header, font=selected_font
                )
                if y_offset + (bbox[3] - bbox[1]) > max_height:
                    logger.warning(
                        f"Table header overflow detected for {invoice_id}, truncating"
                    )
                    break
                draw.text(
                    (x_positions[i], y_offset), header, font=selected_font, fill="black"
                )
                bboxes.append({"bbox": list(bbox), "text": header, "region": "Table"})
            y_offset += (
                max(
                    (
                        bbox[3] - bbox[1]
                        for bbox in [
                            draw.textbbox((x, y_offset), h, font=selected_font)
                            for x, h in zip(x_positions, headers)
                        ]
                    ),
                    default=0,
                )
                + line_spacing
            )

            for item in text_content["table"]:
                values = [
                    item["name"],
                    str(item["quantity"]),
                    f"{item['price']:,}đ",
                    f"{item['total']:,}đ",
                ]
                # Xử lý tên sản phẩm dài, chia thành nhiều dòng nếu cần
                name_lines = []
                name = values[0]
                max_chars_per_line = 20  # Ngưỡng ký tự cho mỗi dòng
                if len(name) > max_chars_per_line:
                    words = name.split()
                    current_line = ""
                    for word in words:
                        if len(current_line) + len(word) + 1 <= max_chars_per_line:
                            current_line += ("" if not current_line else " ") + word
                        else:
                            if current_line:
                                name_lines.append(current_line)
                            current_line = word
                    if current_line:
                        name_lines.append(current_line)
                else:
                    name_lines = [name]

                max_lines = len(name_lines)
                for i, line in enumerate(name_lines):
                    bbox = draw.textbbox(
                        (x_positions[0], y_offset + i * line_spacing),
                        line,
                        font=selected_font,
                    )
                    if y_offset + (bbox[3] - bbox[1]) > max_height:
                        logger.warning(
                            f"Table row overflow detected for {invoice_id}, truncating"
                        )
                        break
                    draw.text(
                        (x_positions[0], y_offset + i * line_spacing),
                        line,
                        font=selected_font,
                        fill="black",
                    )
                    bboxes.append({"bbox": list(bbox), "text": line, "region": "Table"})

                # Vẽ các cột còn lại bắt đầu từ dòng đầu tiên của tên
                base_y_offset = y_offset
                for i, value in enumerate(values[1:], start=1):
                    bbox = draw.textbbox(
                        (x_positions[i], base_y_offset), value, font=selected_font
                    )
                    if base_y_offset + (bbox[3] - bbox[1]) > max_height:
                        logger.warning(
                            f"Table row overflow detected for {invoice_id}, truncating"
                        )
                        break
                    draw.text(
                        (x_positions[i], base_y_offset),
                        value,
                        font=selected_font,
                        fill="black",
                    )
                    bboxes.append(
                        {"bbox": list(bbox), "text": value, "region": "Table"}
                    )
                y_offset += (
                    max(
                        (
                            bbox[3] - bbox[1]
                            for bbox in [
                                draw.textbbox((x, base_y_offset), v, font=selected_font)
                                for x, v in zip(x_positions[1:], values[1:])
                            ]
                            + [
                                draw.textbbox(
                                    (
                                        x_positions[0],
                                        y_offset + (max_lines - 1) * line_spacing,
                                    ),
                                    line,
                                    font=selected_font,
                                )
                                for line in name_lines
                            ]
                        ),
                        default=0,
                    )
                    + line_spacing
                )
                if y_offset > max_height:
                    break

        # Đảm bảo footer_items luôn được gán
        footer_items = [
            f"Tạm tính: {text_content['footer']['subtotal']:,}đ",
            f"Thuế VAT (10%): {text_content['footer']['tax']:,}đ",
            f"Tổng cộng: {text_content['footer']['total_amount']:,}đ",
            text_content["footer"]["note"],
        ]
        footer_bboxes = []
        if "Text" in template["regions"] and y_offset < max_height:
            y_offset += 30
            for text in footer_items:
                bbox = draw.textbbox((margin, y_offset), text, font=selected_font)
                if y_offset + (bbox[3] - bbox[1]) > max_height:
                    logger.warning(
                        f"Footer overflow detected for {invoice_id}, truncating"
                    )
                    break
                draw.text((margin, y_offset), text, font=selected_font, fill="black")
                footer_bboxes.append(
                    {"bbox": list(bbox), "text": text, "region": "Text"}
                )
                y_offset += bbox[3] - bbox[1] + line_spacing

        total_amount_text = f"Tổng cộng: {text_content['footer']['total_amount']:,}đ"
        total_bbox = next(
            (b for b in footer_bboxes if total_amount_text in b["text"]), None
        )
        if (
            not total_bbox
            or total_bbox["bbox"][3] > height
            or total_bbox["bbox"][2] > width
        ):
            logger.error(f"Total amount cropped in {invoice_id}, increasing height")
            new_height = height + 300
            new_image = Image.new("RGB", (width, new_height), "white")
            new_image.paste(image, (0, 0))
            image = new_image
            height = new_height
            max_height = height - 150
            y_offset = max_height - 100
            draw = ImageDraw.Draw(image)
            for text in footer_items:
                bbox = draw.textbbox((margin, y_offset), text, font=selected_font)
                draw.text((margin, y_offset), text, font=selected_font, fill="black")
                bboxes.append({"bbox": list(bbox), "text": text, "region": "Text"})
                y_offset += bbox[3] - bbox[1] + line_spacing
        else:
            bboxes.extend(footer_bboxes)

        image = self.apply_image_effects(image)

        image_path = self.output_dir / f"synthetic_{invoice_id}.png"
        image.save(image_path)
        logger.info(f"Saved synthetic invoice to {image_path}")
        return str(image_path), bboxes

    def generate_dataset(self, num_invoices: int = NUM_INVOICES) -> None:
        """Generate synthetic invoice dataset and combine with real data."""
        logger.info(f"Generating {num_invoices} synthetic invoices")
        print(f"📄 Generating {num_invoices} synthetic invoices...")
        templates = self.analyze_existing_data()
        synthetic_data = []

        template_weights = [1.0] * len(templates)
        total_weight = sum(template_weights)

        for i in range(num_invoices):
            template_probs = [w / total_weight for w in template_weights]
            template = random.choices(templates, weights=template_probs, k=1)[0]
            template_idx = templates.index(template)
            template_weights[template_idx] *= 0.9
            total_weight = sum(template_weights)
            logger.debug(f"Selected template index {template_idx} for invoice {i:04d}")

            invoice_id = f"{i:04d}"
            try:
                image_path, _ = self.generate_synthetic_invoice(template, invoice_id)
                result = self.processor.process_single_invoice(image_path)
                csv_file = (
                    self.output_dir.parent
                    / "output/distilled_data"
                    / f"synthetic_{invoice_id}_dataset.csv"
                )
                if csv_file.exists():
                    df = pd.read_csv(csv_file)
                    synthetic_data.append(df)
                else:
                    logger.warning(f"No CSV generated for synthetic_{invoice_id}")
            except Exception as e:
                logger.error(f"Failed to generate synthetic invoice {invoice_id}: {e}")
                continue

        real_data = []
        for csv_file in self.csv_dir.glob("*.csv"):
            if not csv_file.name.startswith("synthetic"):
                df = pd.read_csv(csv_file)
                real_data.append(df)

        final_data = pd.concat(real_data + synthetic_data, ignore_index=True)
        final_csv = self.output_dir.parent / "output/final_dataset.csv"
        final_data.to_csv(final_csv, index=False, encoding="utf-8")
        logger.info(f"Saved final dataset to {final_csv}")
        print(f"✅ Saved final dataset to {final_csv}")

        print(f"📊 Dataset Statistics:")
        print(f"   - Real invoices: {len(real_data)}")
        print(f"   - Synthetic invoices: {len(synthetic_data)}")
        print(f"   - Total records: {len(final_data)}")


def main():
    """Main function to run the synthetic invoice generator."""
    logger.info("Starting synthetic invoice generation")
    try:
        generator = SyntheticInvoiceGenerator(
            INPUT_DIR, OUTPUT_DIR, CSV_DIR, LAYOUT_DIR, GEMINI_API_KEY
        )
        generator.generate_dataset()
    except Exception as e:
        logger.error(f"Script failed: {e}")
        print(f"ERROR: Script failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
