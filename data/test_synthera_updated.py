import os
import json
import time
import traceback
import numpy as np
from pathlib import Path
from synthera_processor_update import SyntheraInvoiceProcessor
import logging
from surya.detection import DetectionPredictor, parallel_get_boxes
from surya.recognition import RecognitionPredictor
from surya.layout import LayoutPredictor

logging.basicConfig(
    filename='test_synthera.log',
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    filemode='a'
)

logger = logging.getLogger(__name__)

GEMINI_API_KEY = "AIzaSyA5vptqFxTOSDOU1DLNkoEOQPFt9GQl2qM"  # Thay bằng API key thực tế
INPUT_DIR = "/home/stackops/Document_OCR_T3/data/test_invoices"
OUTPUT_DIR = "/home/stackops/Document_OCR_T3/data/test_output"
USE_EASYOCR = False  # Sử dụng Surya 0.14.5

def convert_numpy_types(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, tuple):
        return tuple(convert_numpy_types(item) for item in obj)
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif hasattr(obj, '__dict__'):
        return convert_numpy_types(obj.__dict__)
    return obj

def safe_serialize_check(obj, path="root"):
    try:
        if isinstance(obj, dict):
            for key, value in obj.items():
                safe_serialize_check(value, f"{path}.{key}")
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                safe_serialize_check(item, f"{path}[{i}]")
        elif isinstance(obj, np.integer):
            logger.warning(f"Found numpy int32 at: {path}")
            return False
        elif isinstance(obj, np.floating):
            logger.warning(f"Found numpy float at: {path}")
            return False
        elif isinstance(obj, np.ndarray):
            logger.warning(f"Found numpy array at: {path}")
            return False
        else:
            json.dumps(obj)
    except Exception as e:
        logger.error(f"JSON serialization error at {path}: {e}")
        print(f"❌ JSON serialization error at {path}: {e}")
        return False
    return True

def save_gemini_raw_response(raw_response: str, image_path: str, output_dir: str):
    try:
        if not raw_response:
            logger.warning(f"Gemini raw response is empty for {Path(image_path).name}")
            print(f"⚠️ Gemini raw response is empty")
            return
        filename = Path(image_path).stem
        output_path = os.path.join(output_dir, f"{filename}_gemini_raw.txt")
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(raw_response)
        logger.info(f"Saved Gemini raw response to {output_path}")
        print(f"✅ Saved Gemini raw response to {output_path}")
    except Exception as e:
        logger.error(f"Failed to save Gemini raw response: {e}", exc_info=True)
        print(f"❌ Failed to save Gemini raw response: {e}")

def debug_process_single_image(processor, image_path):
    logger.info(f"DEBUG: Processing {Path(image_path).name}")
    print(f"\n🔍 DEBUG: Processing {Path(image_path).name}")
    print("=" * 60)
    
    try:
        # Step 1: OCR text extraction
        logger.info("Step 1: OCR text extraction")
        print("🔤 Step 1: OCR text extraction...")
        steps_completed = []
        
        try:
            logger.info("Document → Textlines")
            print("🔸 Document → Textlines...")
            textlines = processor.extract_textlines(str(image_path))
            steps_completed.append("text_extraction")
            logger.debug(f"Text extraction OK: {len(textlines)} lines")
            print(f"✅ Text extraction OK: {len(textlines)} lines")
            
            # Log sample textlines for debugging
            if textlines:
                logger.debug(f"Sample textlines: {[t.text for t in textlines[:3]]}")
                print(f"📝 Sample textlines: {[t.text for t in textlines[:3]]}")
            else:
                logger.warning("No textlines extracted")
                print("⚠️ No textlines extracted")
            
            # Check layout data
            filename = Path(image_path).stem
            layout_file = Path(OUTPUT_DIR) / "layout_data" / f"{filename}_layout.json"
            if layout_file.exists():
                with open(layout_file, 'r', encoding='utf-8') as f:
                    layout_data = json.load(f)
                num_regions = len(layout_data.get('layout_regions', []))
                logger.info(f"Layout data found: {num_regions} regions")
                print(f"✅ Layout data: {num_regions} regions")
                if num_regions == 0:
                    logger.warning(f"Empty layout regions for {filename}")
                    print(f"⚠️ Empty layout regions for {filename}")
            else:
                logger.warning(f"No layout data found for {filename}")
                print(f"⚠️ No layout data found")
            
            # Check textlines for numpy types
            logger.info("Checking textlines for numpy types")
            print("🔍 Checking textlines for numpy types...")
            safe_serialize_check(convert_numpy_types(textlines), "textlines")
        except Exception as e:
            logger.error(f"Text extraction failed: {e}", exc_info=True)
            print(f"❌ Text extraction failed: {e}")
            traceback.print_exc()
            return False
        
        try:
            logger.info("Textlines → Annotations (Gemini)")
            print("🔸 Textlines → Annotations (Gemini)...")
            if hasattr(processor, 'distill_with_gemini'):
                annotations = processor.distill_with_gemini(textlines, str(image_path))
                steps_completed.append("gemini_processing")
                logger.debug(f"Gemini processing OK: {len(annotations)} lines")
                print(f"✅ Gemini processing OK: {len(annotations)} lines")
                
                # Log sample annotations for debugging
                if annotations:
                    logger.debug(f"Sample annotations: {[a['cleaned_text'] for a in annotations[:3]]}")
                    print(f"📝 Sample annotations: {[a['cleaned_text'] for a in annotations[:3]]}")
                
                save_gemini_raw_response(getattr(processor, 'last_response', ''), image_path, OUTPUT_DIR)
                
                # Check annotations for numpy types
                logger.info("Checking annotations for numpy types")
                print("🔍 Checking annotations for numpy types...")
                safe_serialize_check(convert_numpy_types(annotations), "annotations")
            else:
                logger.error("distill_with_gemini method missing")
                print("❌ distill_with_gemini method missing")
                return False
        except Exception as e:
            logger.error(f"Gemini processing failed: {e}", exc_info=True)
            print(f"❌ Gemini processing failed: {e}")
            traceback.print_exc()
            return False
        
        try:
            logger.info("Final sample assembly")
            print("🔸 Final sample assembly...")
            sample = processor.process_single_invoice(str(image_path))
            sample = convert_numpy_types(sample)
            steps_completed.append("final_assembly")
            if sample:
                logger.debug("Sample assembly OK")
                print("✅ Sample assembly OK")
                
                # Final check
                logger.info("Final sample serialization check")
                print("🔍 Final sample serialization check...")
                safe_serialize_check(sample, "sample")
                
                try:
                    json_str = json.dumps(sample, indent=2)
                    logger.info("JSON serialization successful")
                    print("✅ JSON serialization successful")
                    return True
                except Exception as json_e:
                    logger.error(f"JSON serialization failed: {json_e}", exc_info=True)
                    print(f"❌ JSON serialization failed: {json_e}")
                    return False
            else:
                logger.error("Sample assembly returned None")
                print("❌ Sample assembly returned None")
                return False
        except Exception as e:
            logger.error(f"Final assembly failed: {e}", exc_info=True)
            print(f"❌ Final assembly failed: {e}")
            traceback.print_exc()
            return False
    
    except Exception as e:
        logger.error(f"Overall processing failed: {e}", exc_info=True)
        print(f"❌ Overall processing failed: {e}")
        traceback.print_exc()
        return False

def check_synthera_processor():
    logger.info("CHECKING SYNTHERA PROCESSOR")
    print("🔍 CHECKING SYNTHERA PROCESSOR...")
    print("=" * 50)
    
    try:
        from synthera_processor_update import SyntheraInvoiceProcessor
        dummy_processor = SyntheraInvoiceProcessor.__new__(SyntheraInvoiceProcessor)
        methods = [method for method in dir(dummy_processor) if not method.startswith('_')]
        logger.debug(f"Available methods: {methods}")
        print(f"📋 Available methods: {methods}")
        
        critical_methods = [
            'process_single_invoice',
            'extract_textlines',
            'distill_with_gemini',
            'extract_text_surya',
            'analyze_layout',
            'recognize_text_surya'
        ]
        
        missing_methods = []
        for method in critical_methods:
            if hasattr(SyntheraInvoiceProcessor, method):
                logger.info(f"Method {method} found")
                print(f"✅ {method}")
            else:
                logger.error(f"Method {method} missing")
                print(f"❌ {method} - MISSING")
                missing_methods.append(method)
        
        if missing_methods:
            logger.error(f"Missing critical methods: {missing_methods}")
            print(f"⚠️ Missing critical methods: {missing_methods}")
            return False
        return True
    except ImportError as e:
        logger.error(f"Cannot import SyntheraInvoiceProcessor: {e}")
        print(f"❌ Cannot import SyntheraInvoiceProcessor: {e}")
        return False
    except Exception as e:
        logger.error(f"Error checking processor: {e}")
        print(f"❌ Error checking processor: {e}")
        return False

def validate_environment():
    logger.info("ENVIRONMENT VALIDATION")
    print("🔍 ENVIRONMENT VALIDATION")
    print("=" * 50)
    
    if not GEMINI_API_KEY or GEMINI_API_KEY == "your_api_key_here":
        logger.error("GEMINI_API_KEY not set")
        print("❌ GEMINI_API_KEY not set")
        return False
    logger.info(f"API Key: {GEMINI_API_KEY[:20]}...")
    print(f"✅ API Key: {GEMINI_API_KEY[:20]}...")
    
    if not Path(INPUT_DIR).exists():
        logger.error(f"Input directory not found: {INPUT_DIR}")
        print(f"❌ Input directory not found: {INPUT_DIR}")
        return False
    logger.info(f"Input directory: {INPUT_DIR}")
    print(f"✅ Input directory: {INPUT_DIR}")
    
    image_files = list(Path(INPUT_DIR).glob("*.jpg")) + list(Path(INPUT_DIR).glob("*.png"))
    if not image_files:
        logger.error(f"No test images found in {INPUT_DIR}")
        print(f"❌ No test images found in {INPUT_DIR}")
        return False
    logger.info(f"Found {len(image_files)} test images")
    print(f"✅ Found {len(image_files)} test images")
    
    if not check_synthera_processor():
        return False
    
    try:
        import cv2
        import numpy as np
        import google.generativeai as genai
        from surya.detection import DetectionPredictor, parallel_get_boxes
        from surya.recognition import RecognitionPredictor
        from surya.layout import LayoutPredictor
        logger.info("Surya OCR (0.14.5) dependencies available")
        print("✅ Surya OCR (0.14.5) dependencies available")
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        print(f"❌ Missing dependency: {e}")
        return False
    
    return True

def main():
    logger.info("SYNTHERA ENHANCED DEBUG MODE")
    print("🐛 SYNTHERA ENHANCED DEBUG MODE")
    print("=" * 60)
    
    if not validate_environment():
        logger.error("Environment validation failed")
        print("\n❌ Environment validation failed. Fix issues above.")
        return
    
    image_files = list(Path(INPUT_DIR).glob("*.jpg")) + list(Path(INPUT_DIR).glob("*.png"))
    logger.info(f"Testing with {len(image_files)} images")
    print(f"\n📷 Testing with {len(image_files)} images:")
    for img in image_files[:2]:
        logger.info(f"Image: {img.name}")
        print(f"   - {img.name}")
    
    try:
        logger.info("Initializing SyntheraInvoiceProcessor")
        print("\n🚀 Initializing SyntheraInvoiceProcessor...")
        processor = SyntheraInvoiceProcessor(
            gemini_api_key=GEMINI_API_KEY,
            input_dir=INPUT_DIR,
            output_dir=OUTPUT_DIR,
            use_easyocr=USE_EASYOCR
        )
        logger.info("Processor initialized successfully")
        print("✅ Processor initialized successfully")
    except Exception as e:
        logger.error(f"Processor initialization failed: {e}", exc_info=True)
        print(f"❌ Processor initialization failed: {e}")
        traceback.print_exc()
        return
    
    success_count = 0
    for i, image_path in enumerate(image_files[:2], 1):
        print(f"\n{'='*80}")
        logger.info(f"DEBUG TEST {i}/2: {image_path.name}")
        print(f"🧪 DEBUG TEST {i}/2: {image_path.name}")
        print(f"{'='*80}")
        
        success = debug_process_single_image(processor, image_path)
        if success:
            success_count += 1
            logger.info(f"Test {i} PASSED")
            print(f"✅ Test {i} PASSED")
        else:
            logger.error(f"Test {i} FAILED")
            print(f"❌ Test {i} FAILED")
        
        if i < len(image_files[:2]):
            logger.info("Waiting 10s before next test")
            print("⏳ Waiting 10s before next test...")
            time.sleep(10)
    
    print(f"\n{'='*80}")
    logger.info("DEBUG SUMMARY")
    print(f"🎯 DEBUG SUMMARY")
    print(f"{'='*80}")
    logger.info(f"Success: {success_count}/2, Failed: {2-success_count}/2")
    print(f"✅ Success: {success_count}/2")
    print(f"❌ Failed: {2-success_count}/2")
    
    if success_count < 2:
        logger.warning("Providing troubleshooting suggestions")
        print("\n🔧 TROUBLESHOOTING SUGGESTIONS:")
        print("1. Check surya_processor.log for layout analysis errors")
        print("2. Verify layout_data/<filename>_layout.json exists and contains regions")
        print("3. Ensure Surya 0.14.5 models are loaded (check GPU memory)")
        print("4. Validate Gemini API key at https://makersuite.google.com")
        print("5. Review test_synthera.log for JSON serialization or layout issues")
    
    logger.info("Check detailed logs in test_synthera.log and surya_processor.log")
    print(f"\n📁 Check detailed logs in test_synthera.log and surya_processor.log")

if __name__ == "__main__":
    main()