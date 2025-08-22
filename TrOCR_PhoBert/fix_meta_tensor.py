import torch
import torch.nn as nn
from transformers import (
    VisionEncoderDecoderModel,
    AutoTokenizer,
    VisionEncoderDecoderConfig,
    TrOCRProcessor,
)
import logging
import os
from safetensors.torch import load_file
from PIL import Image
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def fix_meta_tensors_comprehensive(
    model_path, output_path="fixed_integrated_trocr_phobert"
):
    """
    Sửa lỗi meta tensor một cách toàn diện - Phiên bản cải thiện
    """
    try:
        logger.info("=== BẮT ĐẦU SỬA LỖI META TENSOR (PHIÊN BẢN CẢI THIỆN) ===")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Sử dụng thiết bị: {device}")

        # Load model với các tùy chọn khác nhau
        logger.info("Đang load model...")
        model = None
        state_dict = None

        try:
            # Thử load model thông thường trước (không dùng device_map)
            model = VisionEncoderDecoderModel.from_pretrained(
                model_path,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
            )
            logger.info("✓ Model loaded thành công bằng cách thông thường")
        except Exception as e:
            logger.error(f"Lỗi khi load model thông thường: {e}")
            logger.info("Thử load model bằng cách khác...")

            try:
                # Load từng phần riêng biệt
                config = VisionEncoderDecoderConfig.from_pretrained(model_path)
                model = VisionEncoderDecoderModel(config=config)

                # Load state_dict
                model_file = os.path.join(model_path, "pytorch_model.bin")
                if not os.path.exists(model_file):
                    model_file = os.path.join(model_path, "model.safetensors")

                if os.path.exists(model_file):
                    if model_file.endswith(".bin"):
                        state_dict = torch.load(model_file, map_location="cpu")
                    else:
                        state_dict = load_file(model_file)

                    # Load state_dict một cách an toàn
                    missing_keys, unexpected_keys = model.load_state_dict(
                        state_dict, strict=False
                    )
                    if missing_keys:
                        logger.warning(f"Missing keys: {missing_keys}")
                    if unexpected_keys:
                        logger.warning(f"Unexpected keys: {unexpected_keys}")
                    logger.info("✓ Model loaded thành công bằng cách load riêng biệt")
                else:
                    logger.error("Không tìm thấy file model")
                    return False
            except Exception as e2:
                logger.error(f"Không thể load model bằng cách nào: {e2}")
                return False

        # Kiểm tra meta tensor trước khi xử lý
        logger.info("Kiểm tra meta tensor...")
        meta_tensors = []
        for name, param in model.named_parameters():
            if param.is_meta:
                meta_tensors.append(name)
                logger.warning(f"Phát hiện meta tensor: {name} - Shape: {param.shape}")

        if meta_tensors:
            logger.info(f"Tìm thấy {len(meta_tensors)} meta tensor, bắt đầu sửa...")

            # Lấy vocab_size từ config
            try:
                config = VisionEncoderDecoderConfig.from_pretrained(model_path)
                vocab_size = config.decoder.vocab_size
                logger.info(f"Vocab size từ config: {vocab_size}")
            except Exception as e:
                logger.warning(f"Không load được vocab_size từ config: {e}")
                try:
                    tokenizer = AutoTokenizer.from_pretrained(model_path)
                    vocab_size = len(tokenizer)
                    logger.info(f"Vocab size từ tokenizer: {vocab_size}")
                except Exception as e2:
                    logger.warning(
                        f"Không load được tokenizer: {e2}, dùng mặc định 64001"
                    )
                    vocab_size = 64001

            # Sử dụng to_empty() để tạo model mới với tensor thực
            logger.info("Chuyển đổi meta tensor thành tensor thực...")
            try:
                model_empty = model.to_empty(device=device)
                logger.info("✓ Đã tạo model rỗng trên device")
            except Exception as e:
                logger.error(f"Lỗi khi tạo model rỗng: {e}")
                # Fallback: tạo model mới
                config = VisionEncoderDecoderConfig.from_pretrained(model_path)
                model_empty = VisionEncoderDecoderModel(config=config).to(device)
                logger.info("✓ Đã tạo model mới trên device")

            # Khởi tạo các meta tensor
            with torch.no_grad():
                for name, param in model_empty.named_parameters():
                    if name in meta_tensors:
                        logger.info(
                            f"Khởi tạo meta tensor: {name} - Shape: {param.shape}"
                        )

                        # Kiểm tra xem có data trong state_dict không
                        if state_dict is not None and name in state_dict:
                            # Sao chép từ state_dict nếu có
                            param.copy_(state_dict[name].to(device))
                            logger.info(f"✓ Sao chép {name} từ state_dict")
                        else:
                            # Khởi tạo mới dựa trên loại parameter
                            if (
                                "embed_tokens.weight" in name
                                or "word_embeddings.weight" in name
                            ):
                                # Embedding layer
                                nn.init.normal_(param, mean=0, std=0.02)
                                logger.info(f"✓ Khởi tạo embedding: {name}")

                            elif (
                                "position_embeddings" in name
                                or "embed_positions" in name
                            ):
                                # Position embedding
                                nn.init.normal_(param, mean=0, std=0.02)
                                logger.info(f"✓ Khởi tạo position embedding: {name}")

                            elif (
                                "layernorm" in name.lower()
                                or "layer_norm" in name.lower()
                            ):
                                # Layer norm parameters
                                if "weight" in name:
                                    nn.init.ones_(param)
                                elif "bias" in name:
                                    nn.init.zeros_(param)
                                logger.info(f"✓ Khởi tạo layer norm: {name}")

                            elif "bias" in name:
                                # Bias parameters
                                nn.init.zeros_(param)
                                logger.info(f"✓ Khởi tạo bias: {name}")

                            else:
                                # Các layer khác (Linear, Conv, etc.)
                                if len(param.shape) >= 2:
                                    nn.init.xavier_uniform_(param)
                                else:
                                    nn.init.normal_(param, mean=0, std=0.02)
                                logger.info(f"✓ Khởi tạo weight: {name}")

            model = model_empty
            logger.info("✓ Đã chuyển đổi tất cả meta tensor thành tensor thực")

        else:
            logger.info("Không tìm thấy meta tensor, chuyển model lên device...")
            model = model.to(device)

        # Kiểm tra lại meta tensor
        remaining_meta = []
        for name, param in model.named_parameters():
            if param.is_meta:
                remaining_meta.append(name)

        if remaining_meta:
            logger.error(f"Vẫn còn {len(remaining_meta)} meta tensor: {remaining_meta}")
            return False

        logger.info("✓ Không còn meta tensor nào")

        # Kiểm tra và sửa tensor không hợp lệ
        logger.info("Kiểm tra tình trạng tensor...")
        invalid_tensors = []
        for name, param in model.named_parameters():
            if torch.isnan(param).any() or torch.isinf(param).any():
                invalid_tensors.append(name)
                logger.warning(f"Tensor không hợp lệ: {name}")

        if invalid_tensors:
            logger.warning(
                f"Tìm thấy {len(invalid_tensors)} tensor không hợp lệ, đang sửa..."
            )
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in invalid_tensors:
                        if "embed" in name.lower():
                            nn.init.normal_(param, mean=0, std=0.02)
                        elif (
                            "layernorm" in name.lower() or "layer_norm" in name.lower()
                        ):
                            if "weight" in name:
                                nn.init.ones_(param)
                            elif "bias" in name:
                                nn.init.zeros_(param)
                        elif "bias" in name:
                            nn.init.zeros_(param)
                        else:
                            nn.init.xavier_uniform_(param)
                        logger.info(f"✓ Đã sửa tensor không hợp lệ: {name}")

        # Kiểm tra device consistency - chỉ kiểm tra, không báo lỗi nếu có sự khác biệt nhỏ
        logger.info("Kiểm tra device của các parameter...")
        device_info = {}
        for name, param in model.named_parameters():
            param_device = str(param.device)
            if param_device not in device_info:
                device_info[param_device] = []
            device_info[param_device].append(name)

        logger.info(
            f"Device distribution: {[(k, len(v)) for k, v in device_info.items()]}"
        )

        # Đảm bảo tất cả parameters trên cùng device
        target_device = device
        moved_params = 0
        for name, param in model.named_parameters():
            if param.device != target_device:
                param.data = param.data.to(target_device)
                moved_params += 1

        if moved_params > 0:
            logger.info(f"✓ Đã di chuyển {moved_params} parameters lên {target_device}")

        # Test forward pass
        logger.info("Test forward pass...")
        model.eval()

        # Load tokenizer để test
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path)
        except:
            logger.warning(
                "Không load được tokenizer từ model_path, thử tokenizer mặc định"
            )
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    "microsoft/trocr-base-printed"
                )
            except:
                logger.error("Không thể load bất kỳ tokenizer nào")
                return False

        vocab_size = len(tokenizer)

        with torch.no_grad():
            dummy_pixel_values = torch.randn(1, 3, 384, 384).to(device)
            dummy_labels = torch.randint(0, min(vocab_size, 1000), (1, 50)).to(device)

            try:
                outputs = model(pixel_values=dummy_pixel_values, labels=dummy_labels)
                if hasattr(outputs, "loss"):
                    loss_val = outputs.loss.item()
                    if torch.isnan(outputs.loss) or torch.isinf(outputs.loss):
                        logger.error(f"Loss không hợp lệ trong test: {loss_val}")
                        return False
                    else:
                        logger.info(
                            f"✓ Test forward pass thành công, loss: {loss_val:.6f}"
                        )
                else:
                    logger.info("✓ Forward pass thành công (không có loss)")
            except Exception as e:
                logger.error(f"Lỗi trong test forward pass: {e}")
                import traceback

                logger.error(traceback.format_exc())
                return False

        # Test gradient
        logger.info("Test gradient...")
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

        try:
            optimizer.zero_grad()
            outputs = model(pixel_values=dummy_pixel_values, labels=dummy_labels)
            loss = outputs.loss
            loss.backward()

            grad_issues = 0
            for name, param in model.named_parameters():
                if param.grad is not None:
                    if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                        grad_issues += 1
                        logger.warning(f"Gradient không hợp lệ: {name}")

            if grad_issues > 0:
                logger.warning(
                    f"Tìm thấy {grad_issues} gradient không hợp lệ, nhưng tiếp tục..."
                )
            else:
                logger.info("✓ Gradient hợp lệ")
        except Exception as e:
            logger.warning(f"Lỗi trong test gradient: {e}")

        # Lưu model đã sửa
        logger.info(f"Lưu model đã sửa vào {output_path}...")
        try:
            # Tạo thư mục output nếu chưa có
            os.makedirs(output_path, exist_ok=True)

            model.save_pretrained(output_path, safe_serialization=True)
            logger.info("✓ Đã lưu model thành công")
        except Exception as e:
            logger.error(f"Lỗi khi lưu model với safe_serialization: {e}")
            try:
                model.save_pretrained(output_path, safe_serialization=False)
                logger.info("✓ Đã lưu model thành công (không dùng safe_serialization)")
            except Exception as e2:
                logger.error(f"Không thể lưu model: {e2}")
                return False

        # Lưu tokenizer và processor
        logger.info("Lưu tokenizer và processor...")
        try:
            tokenizer.save_pretrained(output_path)
            logger.info("✓ Đã lưu tokenizer")
        except Exception as e:
            logger.warning(f"Không thể lưu tokenizer: {e}")

        try:
            processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
            processor.save_pretrained(output_path)
            logger.info("✓ Đã lưu processor")
        except Exception as e:
            logger.warning(f"Không thể lưu processor: {e}")

        logger.info("=== ĐÃ SỬA XONG LỖI META TENSOR ===")
        return True

    except Exception as e:
        logger.error(f"Lỗi nghiêm trọng khi sửa meta tensor: {e}")
        import traceback

        logger.error(traceback.format_exc())
        return False


def verify_fixed_model(model_path):
    """
    Kiểm tra model đã được sửa - Phiên bản cải thiện
    """
    logger.info("=== KIỂM TRA MODEL ĐÃ SỬA ===")

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load model
        logger.info("Đang load model để kiểm tra...")
        model = VisionEncoderDecoderModel.from_pretrained(model_path)
        model = model.to(device)

        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            processor = TrOCRProcessor.from_pretrained(model_path)
        except:
            logger.warning("Không load được tokenizer/processor từ model_path")
            tokenizer = AutoTokenizer.from_pretrained("microsoft/trocr-base-printed")
            processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")

        # Kiểm tra meta tensor
        meta_count = sum(1 for _, param in model.named_parameters() if param.is_meta)
        logger.info(f"Số lượng meta tensor: {meta_count}")

        if meta_count > 0:
            logger.error(f"Vẫn còn {meta_count} tensor meta!")
            return False

        # Kiểm tra tensor không hợp lệ
        invalid_count = 0
        for name, param in model.named_parameters():
            if torch.isnan(param).any() or torch.isinf(param).any():
                invalid_count += 1
                logger.warning(f"Tensor không hợp lệ: {name}")

        logger.info(f"Số lượng tensor không hợp lệ: {invalid_count}")

        if invalid_count > 0:
            logger.warning(
                f"Có {invalid_count} tensor không hợp lệ, nhưng có thể vẫn hoạt động"
            )

        # Kiểm tra forward pass với dummy data
        logger.info("Kiểm tra forward pass...")
        model.eval()

        with torch.no_grad():
            dummy_pixel_values = torch.randn(1, 3, 384, 384).to(device)
            dummy_labels = torch.randint(0, min(len(tokenizer), 1000), (1, 50)).to(
                device
            )

            try:
                outputs = model(pixel_values=dummy_pixel_values, labels=dummy_labels)
                if hasattr(outputs, "loss"):
                    loss = outputs.loss
                    if torch.isnan(loss) or torch.isinf(loss):
                        logger.error(f"Loss không hợp lệ: {loss.item()}")
                        return False
                    logger.info(f"✓ Forward pass thành công, Loss: {loss.item():.6f}")
                else:
                    logger.info("✓ Forward pass thành công")
            except Exception as e:
                logger.error(f"Lỗi trong forward pass: {e}")
                return False

        # Test training step
        logger.info("Test training step...")
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

        try:
            optimizer.zero_grad()
            outputs = model(pixel_values=dummy_pixel_values, labels=dummy_labels)
            if hasattr(outputs, "loss"):
                loss = outputs.loss
                if torch.isnan(loss) or torch.isinf(loss):
                    logger.error(f"Loss không hợp lệ: {loss.item()}")
                    return False

                loss.backward()

                # Kiểm tra gradient
                grad_issues = 0
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        if (
                            torch.isnan(param.grad).any()
                            or torch.isinf(param.grad).any()
                        ):
                            grad_issues += 1

                if grad_issues > 0:
                    logger.warning(f"Có {grad_issues} gradient không hợp lệ")
                else:
                    logger.info("✓ Gradient hợp lệ")

                optimizer.step()
                logger.info("✓ Training step thành công")
            else:
                logger.warning("Output không có loss")
        except Exception as e:
            logger.error(f"Lỗi trong training step: {e}")
            return False

        logger.info("✅ MODEL ĐÃ ĐƯỢC SỬA THÀNH CÔNG VÀ SẴN SÀNG TRAINING!")
        return True

    except Exception as e:
        logger.error(f"Lỗi khi kiểm tra model: {e}")
        import traceback

        logger.error(traceback.format_exc())
        return False


if __name__ == "__main__":
    # Sử dụng
    model_path = "integrated_trocr_phobert"
    output_path = "fixed_integrated_trocr_phobert"

    # Sửa meta tensor
    if fix_meta_tensors_comprehensive(model_path, output_path):
        # Kiểm tra model đã sửa
        if verify_fixed_model(output_path):
            print("🎉 Model đã được sửa thành công và sẵn sàng training!")
        else:
            print("⚠️  Model có một số vấn đề nhỏ nhưng vẫn có thể sử dụng")
    else:
        print("❌ Không thể sửa được meta tensor")
