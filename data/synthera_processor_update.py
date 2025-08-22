import os
import json
import time
import numpy as np
import cv2
import logging
import google.generativeai as genai
from pathlib import Path
from typing import List, Tuple, Dict, Any
from dataclasses import dataclass
from PIL import Image
from surya.detection import DetectionPredictor, parallel_get_boxes
from surya.recognition import RecognitionPredictor
from surya.layout import LayoutPredictor
import csv
import re
from pyvi import ViTokenizer

logging.basicConfig(
    filename="surya_processor.log",
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    filemode="a",
)

logger = logging.getLogger(__name__)


@dataclass
class ExtractedText:
    text: str
    bbox: Tuple[int, int, int, int]
    confidence: float
    line_id: str
    layout_region: str
    image_path: str


class SyntheraInvoiceProcessor:
    def __init__(
        self,
        gemini_api_key: str,
        input_dir: str,
        output_dir: str,
        use_easyocr: bool = False,
    ):
        logger.info(
            "Initializing SyntheraInvoiceProcessor with use_easyocr=%s", use_easyocr
        )
        self.gemini_api_key = gemini_api_key
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "raw_extractions").mkdir(exist_ok=True)
        (self.output_dir / "distilled_data").mkdir(exist_ok=True)
        (self.output_dir / "layout_data").mkdir(exist_ok=True)
        (self.output_dir / "image_snippets").mkdir(exist_ok=True)
        (self.output_dir / "bbox_images").mkdir(exist_ok=True)
        self.use_easyocr = use_easyocr

        genai.configure(api_key=gemini_api_key)
        self.model = genai.GenerativeModel("gemini-2.0-flash")
        self.last_response = ""
        self.gemini_cache = {}

        if not use_easyocr:
            logger.info("Loading Surya OCR models (version 0.14.5)...")
            print("🔍 Initializing Surya OCR models...")
            try:
                self.det_predictor = DetectionPredictor()
                self.rec_predictor = RecognitionPredictor()
                self.layout_predictor = LayoutPredictor()
                logger.debug("Surya predictors initialized successfully")
            except Exception as e:
                logger.error(
                    "Failed to initialize Surya OCR: %s", str(e), exc_info=True
                )
                raise RuntimeError(f"Surya initialization failed: {str(e)}") from e
        else:
            raise NotImplementedError("EasyOCR is not supported in this version")

    def preprocess_text(self, text: str) -> Tuple[str, bool]:
        if not text or len(text.strip()) < 3:
            return text, False
        text = re.sub(r"[^\w\s.,/:-]", "", text)
        text = " ".join(text.split())
        try:
            tokens = ViTokenizer.tokenize(text)
            if len(tokens.split()) < 2:
                return text, False
        except Exception:
            return text, False
        if re.search(r"\d{2}/\d{2}/\d{4}", text):
            text = re.sub(r"(\d{2})/(\d{2})/(\d{4})", r"\1/\2/\3", text)
            return text, True
        if re.match(r"^\d+$", text):
            return text, True
        return text, True

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            return None
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)

    def preprocess_small_bbox(
        self, image: np.ndarray, bbox: Tuple[int, int, int, int]
    ) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        height = y2 - y1
        width = x2 - x1
        if height < 15 or width < 15:
            scale = 2.0
            new_height = int(height * scale)
            new_width = int(width * scale)
            snippet = image[y1:y2, x1:x2]
            if snippet.size > 0:
                resized = cv2.resize(
                    snippet, (new_width, new_height), interpolation=cv2.INTER_CUBIC
                )
                return resized
        return image[y1:y2, x1:x2]

    def analyze_layout(self, image: Image.Image) -> List[Dict]:
        logger.info("Analyzing layout for image")
        print("🗺️ Analyzing layout with Surya...")
        try:
            layout_results = list(self.layout_predictor.batch_layout_detection([image]))
            if not layout_results or len(layout_results) != 1:
                logger.warning("No layout regions detected")
                print("⚠️ No layout regions detected")
                return []
            regions = []
            layout_result = layout_results[0]
            if hasattr(layout_result, "bboxes"):
                for idx, region in enumerate(layout_result.bboxes):
                    region_id = getattr(region, "id", f"region_{idx}")
                    region_type = getattr(region, "label", "Unknown")
                    region_bbox = getattr(region, "bbox", None)
                    region_confidence = getattr(region, "confidence", 0.9)
                    if region_bbox is None:
                        continue
                    region_dict = {
                        "id": str(region_id),
                        "type": str(region_type),
                        "bbox": [int(x) for x in region_bbox],
                        "confidence": float(region_confidence),
                    }
                    regions.append(region_dict)
                    logger.debug(f"Added region {idx}: {region_dict}")
            logger.info(f"Detected {len(regions)} layout regions")
            print(f"✅ Detected {len(regions)} layout regions")
            return regions
        except Exception as e:
            logger.error(f"Layout analysis failed: {str(e)}", exc_info=True)
            print(f"❌ Layout analysis failed: {e}")
            return []

    def extract_text_surya(self, image_path: str) -> List[Dict[str, Any]]:
        logger.info(f"Extracting bboxes with Surya for {image_path}")
        print("🔍 Extracting bboxes with Surya...")
        try:
            image = Image.open(image_path).convert("RGB")
            orig_size = [image.width, image.height]
            logger.debug(f"Image loaded: size={orig_size}")
            cv_image = cv2.imread(str(image_path))
            if cv_image is None:
                logger.error(f"Failed to read image {image_path} with OpenCV")
                raise ValueError(f"Cannot read image {image_path} with OpenCV")
            cv_image = self.preprocess_image(cv_image)
            if cv_image is None:
                logger.error(f"Image preprocessing failed for {image_path}")
                raise ValueError(f"Image preprocessing failed for {image_path}")
            layout_regions = self.analyze_layout(image)
            if not layout_regions:
                logger.warning(
                    "No layout regions found, falling back to full text detection"
                )
                print("⚠️ No layout regions, using full image detection")
            logger.info("Starting text detection")
            det_preds = list(self.det_predictor.batch_detection([image]))
            logger.debug(f"Detection predictions: {len(det_preds)} items")
            if not det_preds or len(det_preds) != 1:
                logger.error("No detection predictions returned")
                print("❌ No detection predictions")
                return []
            heatmaps_list, sizes_list = det_preds[0]
            if len(heatmaps_list) != 1 or len(sizes_list) != 1:
                logger.error(
                    "Invalid detection structure: heatmaps=%d, sizes=%d",
                    len(heatmaps_list),
                    len(sizes_list),
                )
                print(
                    f"❌ Invalid detection: heatmaps={len(heatmaps_list)}, sizes={len(sizes_list)}"
                )
                return []
            heatmap, affinity_map = heatmaps_list[0]
            logger.debug(
                f"Heatmap shape: {heatmap.shape}, Affinity map shape: {affinity_map.shape}"
            )
            bboxes_result = parallel_get_boxes(
                (heatmap, affinity_map), orig_size, include_maps=False
            )
            bboxes = bboxes_result.bboxes
            logger.info(f"Detected {len(bboxes)} bboxes")
            print(f"✅ Detected {len(bboxes)} bboxes")
            filtered_bboxes = []
            for idx, bbox in enumerate(bboxes):
                x1, y1, x2, y2 = [int(x) for x in bbox.bbox]
                width = x2 - x1
                height = y2 - y1
                aspect_ratio = width / height if height > 0 else float("inf")
                filtered_bboxes.append(bbox)  # Giữ tất cả bbox, bỏ ngưỡng lọc
                logger.debug(
                    f"Kept bbox {idx}: [{x1}, {y1}, {x2}, {y2}] (width={width}, height={height}, aspect_ratio={aspect_ratio})"
                )
            logger.info(f"Filtered to {len(filtered_bboxes)} valid bboxes")
            print(f"✅ Filtered to {len(filtered_bboxes)} valid bboxes")
            image_with_bbox = cv_image.copy()
            for bbox in filtered_bboxes:
                x1, y1, x2, y2 = [int(x) for x in bbox.bbox]
                cv2.rectangle(image_with_bbox, (x1, y1), (x2, y2), (0, 255, 0), 2)
            image_name = Path(image_path).stem
            bbox_image_path = (
                self.output_dir / "bbox_images" / f"{image_name}_with_bbox.png"
            )
            cv2.imwrite(str(bbox_image_path), image_with_bbox)
            logger.info(f"Saved image with bbox to {bbox_image_path}")
            print(f"✅ Saved image with bbox to {bbox_image_path}")
            assigned_bboxes = []
            for bbox in filtered_bboxes:
                bbox_center = (
                    (bbox.bbox[0] + bbox.bbox[2]) / 2,
                    (bbox.bbox[1] + bbox.bbox[3]) / 2,
                )
                assigned_region = "Unknown"
                for region in layout_regions:
                    r_bbox = region["bbox"]
                    if (
                        r_bbox[0] <= bbox_center[0] <= r_bbox[2]
                        and r_bbox[1] <= bbox_center[1] <= r_bbox[3]
                    ):
                        assigned_region = region["type"]
                        break
                assigned_bboxes.append((bbox, assigned_region))
            logger.debug(f"Assigned {len(assigned_bboxes)} bboxes to layout regions")
            results = []
            for idx, (bbox, region) in enumerate(assigned_bboxes):
                try:
                    x1, y1, x2, y2 = [int(x) for x in bbox.bbox]
                    snippet = self.preprocess_small_bbox(cv_image, (x1, y1, x2, y2))
                    if snippet.size == 0:
                        logger.warning(f"Bbox {idx} is empty, skipping")
                        continue
                    snippet_path = (
                        self.output_dir
                        / "image_snippets"
                        / f"{image_name}_bbox_{idx}.png"
                    )
                    cv2.imwrite(str(snippet_path), snippet)
                    logger.debug(f"Saved snippet to {snippet_path}")
                    result = {
                        "bbox_id": f"{image_name}_{idx}",
                        "bbox": [x1, y1, x2, y2],
                        "snippet_path": str(snippet_path),
                        "layout_region": region,
                    }
                    results.append(result)
                except Exception as e:
                    logger.warning(f"Failed to save snippet for bbox {idx}: {e}")
                    continue
            layout_data = {
                "image_path": str(image_path),
                "layout_regions": layout_regions,
                "total_bboxes": len(bboxes),
                "valid_bboxes": len(filtered_bboxes),
                "total_snippets": len(results),
            }
            layout_file = self.output_dir / "layout_data" / f"{image_name}_layout.json"
            with open(layout_file, "w", encoding="utf-8") as f:
                json.dump(layout_data, f, ensure_ascii=False, indent=2)
            logger.info(f"Saved layout data to {layout_file}")
            print(f"✅ Saved layout data to {layout_file}")
            logger.info(f"Surya extracted {len(results)} bboxes")
            print(f"✅ Surya extracted {len(results)} bboxes")
            return results
        except Exception as e:
            logger.error(
                f"Surya extraction failed for {image_path}: {e}", exc_info=True
            )
            print(f"❌ Surya extraction failed: {e}")
            return []

    def recognize_text_surya(
        self, snippets: List[Dict[str, Any]], image_path: str
    ) -> List[ExtractedText]:
        logger.info(f"Recognizing text from original image {image_path}")
        print("🔍 Recognizing text from original image...")
        try:
            image = Image.open(image_path).convert("RGB")
            bboxes = [tuple(snippet["bbox"]) for snippet in snippets]
            if not bboxes:
                logger.warning("No valid bboxes for recognition")
                print("⚠️ No valid bboxes for recognition")
                return []
            recognition_result = self.rec_predictor(
                images=[image], bboxes=[bboxes], task_names=["ocr_with_boxes"]
            )
            text_lines = recognition_result[0].text_lines if recognition_result else []
            logger.debug(f"Raw text lines from rec_predictor: {len(text_lines)}")
            if not text_lines:
                logger.warning(f"No text recognized for {image_path}")
                print(f"⚠️ No text recognized for {image_path}")
                return []
            extracted_texts = []
            image_name = Path(image_path).stem
            for idx, text_line in enumerate(text_lines):
                text = str(text_line.text).strip()
                if not text or text.isspace():
                    logger.warning(f"Empty text for line {idx}, skipping")
                    continue
                confidence = (
                    float(text_line.confidence)
                    if hasattr(text_line, "confidence")
                    else 0.9
                )
                line_bbox = (
                    tuple(int(x) for x in text_line.bbox)
                    if hasattr(text_line, "bbox")
                    else None
                )
                if not line_bbox:
                    logger.warning(f"No bbox for line {idx}, skipping")
                    continue
                matched_snippet = None
                for snippet in snippets:
                    snippet_bbox = tuple(snippet["bbox"])
                    if (
                        abs(line_bbox[0] - snippet_bbox[0]) < 10
                        and abs(line_bbox[1] - snippet_bbox[1]) < 10
                        and abs(line_bbox[2] - snippet_bbox[2]) < 10
                        and abs(line_bbox[3] - snippet_bbox[3]) < 10
                    ):
                        matched_snippet = snippet
                        break
                if not matched_snippet:
                    logger.warning(
                        f"No matching snippet for line {idx} with bbox {line_bbox}"
                    )
                    continue
                extracted_texts.append(
                    ExtractedText(
                        text=text,
                        bbox=line_bbox,
                        confidence=confidence,
                        line_id=matched_snippet["bbox_id"],
                        layout_region=matched_snippet["layout_region"],
                        image_path=matched_snippet["snippet_path"],
                    )
                )
                logger.debug(
                    f"Recognized text for {matched_snippet['bbox_id']}: {text}"
                )
            logger.info(f"Recognized {len(extracted_texts)} text lines")
            print(f"✅ Recognized {len(extracted_texts)} text lines")
            return extracted_texts
        except Exception as e:
            logger.error(
                f"Text recognition failed for {image_path}: {e}", exc_info=True
            )
            print(f"❌ Text recognition failed: {e}")
            return []

    def distill_with_gemini(
        self, textlines: List[ExtractedText], image_path: str
    ) -> List[Dict]:
        logger.info(
            f"Distilling textlines for {image_path} (Total lines: {len(textlines)})"
        )
        print(
            f"\n🧠 STEP 2: Textlines → LLM Distillation (Total lines: {len(textlines)})"
        )
        try:
            to_process = []
            cleaned_lines = []
            for et in textlines:
                preprocessed_text, needs_gemini = self.preprocess_text(et.text)
                if not needs_gemini:
                    cleaned_lines.append(
                        {
                            "line_id": et.line_id,
                            "original_text": et.text,
                            "cleaned_text": preprocessed_text,
                            "confidence": et.confidence,
                            "layout_region": et.layout_region,
                            "image_path": et.image_path,
                            "bbox": et.bbox,
                        }
                    )
                else:
                    to_process.append((et, preprocessed_text))
            logger.debug(
                f"Initial cleaned_lines count: {len(cleaned_lines)}, to_process count: {len(to_process)}"
            )

            batch_size = (
                40  # Giảm batch_size để tránh vượt quá giới hạn token của Gemini
            )
            total_batches = (len(to_process) + batch_size - 1) // batch_size
            for i in range(0, len(to_process), batch_size):
                batch = to_process[i : i + batch_size]
                prompt = f"""
                Bạn là chuyên gia xử lý văn bản tiếng Việt. Tôi cung cấp danh sách văn bản thô từ OCR, cần sửa lỗi chính tả và chuẩn hóa.
                RAW TEXT:
                {chr(10).join(f"{j+1}. {et[1]} (ID: {et[0].line_id}, Region: {et[0].layout_region})" for j, et in enumerate(batch))}
                Vui lòng:
                1. Sửa lỗi chính tả, dấu thanh, định dạng số, ngày tháng (VD: 14/08/2023).
                2. Loại bỏ nhiễu, ký tự lạ.
                3. Trả về JSON hợp lệ:
                {{
                    "corrected_lines": [
                        {{
                            "line_id": "ID dòng",
                            "original_text": "Văn bản gốc",
                            "cleaned_text": "Văn bản đã sửa",
                            "confidence": 0.95
                        }}
                    ]
                }}
                LƯU Ý:
                - Chỉ trả về JSON hợp lệ, không có chú thích.
                - Đảm bảo giá trị null được viết là null.
                """
                batch_key = f"{image_path}_{i}"  # Tạo key duy nhất cho mỗi batch
                if batch_key in self.gemini_cache:
                    response_text = self.gemini_cache[batch_key]
                    logger.info(
                        f"Using cached response for batch {i//batch_size + 1}/{total_batches}"
                    )
                    print(
                        f"📦 Using cached response for batch {i//batch_size + 1}/{total_batches}"
                    )
                else:
                    logger.info(
                        f"Making Gemini API call for batch {i//batch_size + 1}/{total_batches}"
                    )
                    print(
                        f"🔄 Making Gemini API call for batch {i//batch_size + 1}/{total_batches}"
                    )
                    try:
                        response = self.model.generate_content(prompt)
                        response_text = response.text
                        self.last_response = response_text
                        self.gemini_cache[batch_key] = response_text
                    except Exception as e:
                        logger.error(
                            f"Gemini API call failed for batch {i//batch_size + 1}: {str(e)}"
                        )
                        print(
                            f"❌ Gemini API call failed for batch {i//batch_size + 1}: {str(e)}"
                        )
                        continue

                    # Delay 4 seconds to respect rate limit (15 requests/minute)
                    if i + batch_size < len(to_process):
                        logger.info("Waiting 4 seconds to respect rate limit...")
                        print("⏳ Waiting 4 seconds to respect rate limit...")
                        time.sleep(4)

                if "```json" in response_text:
                    response_text = response_text.split("```json")[1].split("```")[0]
                try:
                    distilled_data = json.loads(response_text.strip())
                    logger.debug(
                        f"Distilled data for batch {i//batch_size + 1}: {distilled_data}"
                    )
                    for corrected in distilled_data["corrected_lines"]:
                        et = next(
                            (
                                e[0]
                                for e in batch
                                if e[0].line_id == corrected["line_id"]
                            ),
                            None,
                        )
                        if et:
                            cleaned_lines.append(
                                {
                                    "line_id": et.line_id,
                                    "original_text": et.text,
                                    "cleaned_text": corrected["cleaned_text"],
                                    "confidence": corrected["confidence"],
                                    "layout_region": et.layout_region,
                                    "image_path": et.image_path,
                                    "bbox": et.bbox,
                                }
                            )
                except json.JSONDecodeError as e:
                    logger.error(
                        f"Failed to parse JSON response for batch {i//batch_size + 1}: {str(e)}"
                    )
                    print(
                        f"⚠️ Failed to parse JSON response for batch {i//batch_size + 1}: {str(e)}"
                    )
                    continue

            logger.debug(f"Final cleaned_lines count: {len(cleaned_lines)}")
            print(f"📊 Final cleaned_lines count: {len(cleaned_lines)}")
            cleaned_lines.sort(key=lambda x: (x["bbox"][1], x["bbox"][0]))
            csv_file = (
                self.output_dir
                / "distilled_data"
                / f"{Path(image_path).stem}_dataset.csv"
            )
            with open(csv_file, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    ["image_path", "transcription", "bbox", "layout_region"]
                )
                for line in cleaned_lines:
                    writer.writerow(
                        [
                            line["image_path"],
                            line["cleaned_text"],
                            json.dumps(line["bbox"]),
                            line["layout_region"],
                        ]
                    )
            logger.info(f"Saved dataset to {csv_file} with {len(cleaned_lines)} lines")
            print(f"✅ Saved dataset to {csv_file} with {len(cleaned_lines)} lines")
            return cleaned_lines
        except Exception as e:
            logger.error(f"Gemini distillation failed: {str(e)}", exc_info=True)
            print(f"❌ Gemini distillation failed: {str(e)}")
            return []

    def extract_textlines(self, image_path: str) -> List[ExtractedText]:
        logger.info(f"Starting textline extraction for {image_path}")
        print(f"\n📋 STEP 1: Document → Textlines")
        try:
            snippets = self.extract_text_surya(image_path)
            extracted_texts = self.recognize_text_surya(snippets, image_path)
            logger.info(f"Extracted {len(extracted_texts)} text lines")
            print(f"✅ Extracted {len(extracted_texts)} text lines")
            return extracted_texts
        except Exception as e:
            logger.error(
                f"Textline extraction failed for {image_path}: {str(e)}", exc_info=True
            )
            print(f"❌ Textline extraction failed: {str(e)}")
            return []

    def process_single_invoice(self, image_path: str) -> Dict[str, Any]:
        logger.info(f"Processing single invoice: {image_path}")
        print(f"\n🏭 SYNTHERA PIPELINE: {Path(image_path).name}")
        try:
            textlines = self.extract_textlines(image_path)
            distilled_data = self.distill_with_gemini(textlines, image_path)
            logger.info(f"Pipeline completed successfully for {image_path}")
            print(f"✅ Pipeline completed for {image_path}")
            return {"textlines": distilled_data}
        except Exception as e:
            logger.error(f"Pipeline failed for {image_path}: {str(e)}", exc_info=True)
            print(f"❌ Pipeline failed: {str(e)}")
            return {}
