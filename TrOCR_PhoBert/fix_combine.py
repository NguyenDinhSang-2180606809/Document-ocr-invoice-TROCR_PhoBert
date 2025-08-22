import torch
import torch.nn as nn
from transformers import (
    VisionEncoderDecoderModel,
    ViTModel,
    RobertaForCausalLM,
    RobertaConfig,
    AutoTokenizer,
    AutoConfig,
    TrOCRProcessor,
)
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Custom Cross-Attention Components
class RobertaCrossAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self = nn.MultiheadAttention(
            config.hidden_size,
            config.num_attention_heads,
            dropout=config.attention_probs_dropout_prob,
        )
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        self.output = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, hidden_states, encoder_hidden_states, attention_mask=None):
        attn_output, attn_weights = self.self(
            hidden_states,
            encoder_hidden_states,
            encoder_hidden_states,
            attn_mask=attention_mask,
        )
        attn_output = self.dropout(attn_output)
        attn_output = self.output(attn_output)
        return attn_output, attn_weights


class RobertaIntermediate(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.intermediate_size)
        self.intermediate_act_fn = nn.GELU()

    def forward(self, hidden_states):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.intermediate_act_fn(hidden_states)
        return hidden_states


class RobertaOutput(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class RobertaDecoderWithCrossAttention(RobertaForCausalLM):
    def __init__(self, config):
        super().__init__(config)

        # Add cross-attention layers to encoder of Roberta
        for layer in self.roberta.encoder.layer:
            if not hasattr(layer, "crossattention"):
                layer.crossattention = RobertaCrossAttention(config)
                layer.intermediate_cross = RobertaIntermediate(config)
                layer.output_cross = RobertaOutput(config)

    def forward(self, input_ids, encoder_hidden_states=None, **kwargs):
        """Forward pass with cross-attention logic"""
        outputs = super().forward(input_ids, **kwargs)

        if encoder_hidden_states is not None:
            # Apply cross-attention
            hidden_states = outputs[0]
            all_hidden_states = ()
            all_cross_attentions = ()

            for i, layer in enumerate(self.roberta.encoder.layer):
                if hasattr(layer, "crossattention"):
                    cross_attn_output, cross_attn_weights = layer.crossattention(
                        hidden_states,
                        encoder_hidden_states,
                        attention_mask=kwargs.get("encoder_attention_mask", None),
                    )

                    # Apply intermediate and output layers
                    intermediate_output = layer.intermediate_cross(cross_attn_output)
                    hidden_states = layer.output_cross(
                        intermediate_output, hidden_states
                    )

                    all_hidden_states += (hidden_states,)
                    all_cross_attentions += (cross_attn_weights,)

            outputs = (
                (hidden_states,)
                + outputs[1:]
                + (all_hidden_states, all_cross_attentions)
            )

        return outputs


class UnifiedTrOCRPhoBERTFixer:
    """Unified class để fix và tạo TrOCR PhoBERT model"""

    def __init__(
        self,
        base_model_path="microsoft/trocr-base-printed",
        phobert_path="vinai/phobert-base",
        existing_model_path=None,
    ):
        self.base_model_path = base_model_path
        self.phobert_path = phobert_path
        self.existing_model_path = existing_model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load existing model if provided
        if existing_model_path:
            self.model = VisionEncoderDecoderModel.from_pretrained(existing_model_path)
            self.tokenizer = AutoTokenizer.from_pretrained(
                f"{existing_model_path}/tokenizer"
            )

    def create_new_model(self, output_path="new_trocr_phobert"):
        """Tạo model TrOCR với PhoBERT decoder mới từ đầu"""
        logger.info("🚀 Creating new TrOCR + PhoBERT model from scratch...")

        # 1. Load base TrOCR model
        logger.info("Loading base TrOCR model...")
        base_model = VisionEncoderDecoderModel.from_pretrained(self.base_model_path)

        # 2. Load PhoBERT tokenizer và config
        logger.info("Loading PhoBERT components...")
        phobert_tokenizer = AutoTokenizer.from_pretrained(self.phobert_path)
        phobert_config = AutoConfig.from_pretrained(self.phobert_path)

        # 3. Setup PhoBERT tokenizer properly
        self._setup_phobert_tokenizer(phobert_tokenizer)

        # 4. Modify PhoBERT config for decoder usage
        decoder_config = self._create_decoder_config(phobert_config, phobert_tokenizer)

        # 5. Create new decoder with cross-attention
        logger.info("Creating decoder with cross-attention...")
        decoder = RobertaDecoderWithCrossAttention(decoder_config)

        # 6. Create new model
        logger.info("Assembling final model...")
        new_model = VisionEncoderDecoderModel(
            encoder=base_model.encoder, decoder=decoder
        )

        # 7. Fix model configuration
        self._fix_model_config(new_model, phobert_tokenizer, decoder_config)

        # 8. Initialize cross-attention weights
        self._initialize_cross_attention_weights(new_model)

        # 9. Apply additional fixes
        self._apply_comprehensive_fixes(new_model, phobert_tokenizer)

        # 10. Apply gradient stabilization (NEW)
        logger.info("🔧 Applying gradient stabilization fixes...")
        self._apply_gradient_stabilization(new_model)

        # 11. Create training configurations (NEW)
        training_config = self.create_training_config()
        optimizer_config = self.create_optimizer_config(new_model)

        # 12. Save everything including configs
        logger.info(f"Saving to {output_path}...")
        new_model.save_pretrained(output_path)
        phobert_tokenizer.save_pretrained(f"{output_path}/tokenizer")

        # Save training configs
        import json

        with open(f"{output_path}/training_config.json", "w") as f:
            json.dump(training_config, f, indent=2)

        with open(f"{output_path}/optimizer_config.json", "w") as f:
            # Convert tensor params to placeholder for JSON serialization
            json_config = {
                k: v for k, v in optimizer_config.items() if k != "param_groups"
            }
            json_config["param_groups_info"] = [
                {k: v for k, v in group.items() if k != "params"}
                for group in optimizer_config["param_groups"]
            ]
            json.dump(json_config, f, indent=2)

        # Save processor
        processor = TrOCRProcessor.from_pretrained(self.base_model_path)
        processor.save_pretrained(f"{output_path}/processor")

        logger.info("✅ New model with gradient fixes created successfully!")
        logger.info("📋 Training config saved to training_config.json")
        logger.info("⚙️ Optimizer config saved to optimizer_config.json")

        return new_model, phobert_tokenizer, processor

    def fix_existing_model(self, output_path=None):
        """Fix model đã có sẵn"""
        if not self.existing_model_path:
            logger.error("❌ No existing model path provided!")
            return False

        logger.info("🔧 Fixing existing TrOCR PhoBERT model...")

        # 1. Verify token alignment
        if not self._verify_token_alignment():
            logger.error(
                "❌ Token alignment issues detected. Please fix tokenizer first."
            )
            return False

        # 2. Fix model initialization
        self._fix_model_initialization()

        # 3. Add cross attention projection if needed
        self._add_cross_attention_projection()

        # 4. Apply weight initialization fix
        self._apply_weight_initialization_fix()

        # 5. Add training optimizations
        self._add_training_optimizations()

        # 6. Save fixed model
        if output_path:
            self._save_fixed_model(output_path)

        logger.info("🎉 Existing model fix completed!")
        return True

    def _setup_phobert_tokenizer(self, tokenizer):
        """Setup PhoBERT tokenizer với special tokens đúng cách"""
        logger.info("Setting up PhoBERT tokenizer...")

        if not hasattr(tokenizer, "bos_token") or tokenizer.bos_token is None:
            tokenizer.bos_token = tokenizer.cls_token or "<s>"

        if not hasattr(tokenizer, "eos_token") or tokenizer.eos_token is None:
            tokenizer.eos_token = tokenizer.sep_token or "</s>"

        if not hasattr(tokenizer, "pad_token") or tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.unk_token or "<pad>"

        logger.info(f"BOS token: {tokenizer.bos_token}")
        logger.info(f"EOS token: {tokenizer.eos_token}")
        logger.info(f"PAD token: {tokenizer.pad_token}")

    def _create_decoder_config(self, phobert_config, tokenizer):
        """Tạo decoder config với cross-attention"""
        logger.info("Creating decoder config with cross-attention...")

        decoder_config = phobert_config.__class__(**phobert_config.__dict__)

        decoder_config.add_cross_attention = True
        decoder_config.is_decoder = True
        decoder_config.vocab_size = len(tokenizer)
        decoder_config.bos_token_id = tokenizer.bos_token_id
        decoder_config.eos_token_id = tokenizer.eos_token_id
        decoder_config.pad_token_id = tokenizer.pad_token_id
        decoder_config.encoder_hidden_size = 768  # ViT-base hidden size

        logger.info(f"Decoder config - vocab_size: {decoder_config.vocab_size}")
        logger.info(
            f"Decoder config - cross_attention: {decoder_config.add_cross_attention}"
        )

        return decoder_config

    def _fix_model_config(self, model, tokenizer, decoder_config):
        """Fix model configuration"""
        logger.info("Fixing model configuration...")

        model.config.decoder_start_token_id = tokenizer.bos_token_id
        model.config.eos_token_id = tokenizer.eos_token_id
        model.config.pad_token_id = tokenizer.pad_token_id
        model.config.vocab_size = len(tokenizer)
        model.config.decoder = decoder_config
        model.config.max_length = 128

        if model.decoder.config.vocab_size != len(tokenizer):
            logger.info(
                f"Resizing decoder embeddings: {model.decoder.config.vocab_size} -> {len(tokenizer)}"
            )
            model.decoder.resize_token_embeddings(len(tokenizer))

        logger.info(
            f"  - decoder_start_token_id: {model.config.decoder_start_token_id}"
        )
        logger.info(f"  - eos_token_id: {model.config.eos_token_id}")
        logger.info(f"  - pad_token_id: {model.config.pad_token_id}")
        logger.info(f"  - vocab_size: {model.config.vocab_size}")

    def _initialize_cross_attention_weights(self, model):
        """Initialize cross-attention weights properly"""
        logger.info("Initializing cross-attention weights...")

        try:
            cross_attn_layers = []

            if hasattr(model.decoder, "roberta") and hasattr(
                model.decoder.roberta, "encoder"
            ):
                for i, layer in enumerate(model.decoder.roberta.encoder.layer):
                    if hasattr(layer, "crossattention"):
                        cross_attn_layers.append(layer.crossattention)

            logger.info(f"Found {len(cross_attn_layers)} cross-attention layers")

            if cross_attn_layers:
                for i, cross_attn in enumerate(cross_attn_layers):
                    std = 0.02
                    # Initialize multihead attention weights
                    for param in cross_attn.self.parameters():
                        if param.dim() > 1:
                            nn.init.xavier_uniform_(param)
                        else:
                            nn.init.zeros_(param)

                    # Initialize output projection
                    nn.init.xavier_uniform_(cross_attn.output.weight)
                    if cross_attn.output.bias is not None:
                        nn.init.zeros_(cross_attn.output.bias)

                    logger.info(f"✅ Initialized cross-attention layer {i}")

                logger.info("✅ Cross-attention weights initialized successfully")
            else:
                logger.warning("❌ No cross-attention layers found for initialization!")

        except Exception as e:
            logger.error(f"Cross-attention initialization failed: {e}")

    def _apply_comprehensive_fixes(self, model, tokenizer):
        """Apply comprehensive fixes to the model"""
        logger.info("🔧 Applying comprehensive fixes...")

        # Fix PAD token embedding
        embeddings = model.decoder.get_input_embeddings()
        pad_token_id = tokenizer.pad_token_id

        if pad_token_id is not None:
            with torch.no_grad():
                embeddings.weight[pad_token_id] = (
                    torch.randn_like(embeddings.weight[pad_token_id]) * 0.02
                )
            logger.info(f"✅ Fixed PAD token embedding (ID: {pad_token_id})")

        # Fix LM head initialization
        if hasattr(model.decoder, "lm_head"):
            lm_head = model.decoder.lm_head
            if hasattr(lm_head, "decoder"):
                with torch.no_grad():
                    nn.init.xavier_uniform_(lm_head.decoder.weight)
                    if lm_head.decoder.bias is not None:
                        nn.init.zeros_(lm_head.decoder.bias)
                logger.info("✅ Re-initialized LM head weights")

        # Enable gradient checkpointing
        model.gradient_checkpointing_enable()

        # Set label smoothing
        model.config.label_smoothing = 0.1

        logger.info("✅ Applied comprehensive fixes")

    # Methods for fixing existing models
    def _fix_model_initialization(self):
        """Fix khởi tạo model"""
        logger.info("🔧 Fixing model initialization...")

        # Fix PAD token embedding
        embeddings = self.model.decoder.get_input_embeddings()
        pad_token_id = self.tokenizer.pad_token_id

        if pad_token_id is not None:
            with torch.no_grad():
                embeddings.weight[pad_token_id] = (
                    torch.randn_like(embeddings.weight[pad_token_id]) * 0.02
                )
            logger.info(f"✅ Fixed PAD token embedding (ID: {pad_token_id})")

        # Fix LM head initialization
        if hasattr(self.model.decoder, "lm_head"):
            lm_head = self.model.decoder.lm_head
            if hasattr(lm_head, "decoder"):
                with torch.no_grad():
                    nn.init.xavier_uniform_(lm_head.decoder.weight)
                    if lm_head.decoder.bias is not None:
                        nn.init.zeros_(lm_head.decoder.bias)
                logger.info("✅ Re-initialized LM head weights")

        # Set proper generation config
        self.model.config.decoder_start_token_id = self.tokenizer.bos_token_id
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        self.model.config.eos_token_id = self.tokenizer.eos_token_id
        self.model.config.vocab_size = len(self.tokenizer)
        self.model.config.max_length = 128

        logger.info("✅ Updated model config")

    def _add_cross_attention_projection(self):
        """Thêm projection layer cho cross attention nếu cần"""
        encoder_hidden_size = self.model.encoder.config.hidden_size
        decoder_hidden_size = self.model.decoder.config.hidden_size

        if encoder_hidden_size != decoder_hidden_size:
            logger.info(
                f"🔧 Adding cross attention projection: {encoder_hidden_size} -> {decoder_hidden_size}"
            )
            projection = nn.Linear(encoder_hidden_size, decoder_hidden_size)
            self.model.encoder.projection = projection

    def _verify_token_alignment(self):
        """Kiểm tra token alignment"""
        logger.info("🔍 Verifying token alignment...")

        vocab_size = len(self.tokenizer)
        embed_size = self.model.decoder.get_input_embeddings().weight.size(0)

        if vocab_size != embed_size:
            logger.warning(
                f"❌ Vocab size mismatch: tokenizer={vocab_size}, embeddings={embed_size}"
            )
            return False

        # Check special tokens
        special_tokens = {
            "pad": self.tokenizer.pad_token_id,
            "bos": self.tokenizer.bos_token_id,
            "eos": self.tokenizer.eos_token_id,
            "unk": self.tokenizer.unk_token_id,
        }

        for name, token_id in special_tokens.items():
            if token_id is None or token_id >= vocab_size:
                logger.warning(f"❌ Invalid {name} token ID: {token_id}")
                return False

        logger.info("✅ Token alignment is correct")
        return True

    def _apply_weight_initialization_fix(self):
        """Apply proper weight initialization cho decoder"""
        logger.info("🔧 Applying weight initialization fix...")

        decoder = self.model.decoder

        for name, module in decoder.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        logger.info("✅ Applied weight initialization fix")

    def _add_training_optimizations(self):
        """Thêm các tối ưu cho training"""
        logger.info("🔧 Adding training optimizations...")

        self.model.gradient_checkpointing_enable()
        self.model.config.label_smoothing = 0.1

        if hasattr(self.model.decoder.config, "attention_probs_dropout_prob"):
            self.model.decoder.config.attention_probs_dropout_prob = 0.1

        logger.info("✅ Added training optimizations")

    def _save_fixed_model(self, output_path):
        """Lưu model đã fix"""
        logger.info(f"💾 Saving fixed model to {output_path}...")

        self.model.save_pretrained(output_path)
        self.tokenizer.save_pretrained(f"{output_path}/tokenizer")

        try:
            processor = TrOCRProcessor.from_pretrained(
                f"{self.existing_model_path}/processor"
            )
            processor.save_pretrained(f"{output_path}/processor")
        except:
            logger.warning("Could not save processor")

        logger.info("✅ Model saved successfully")

    def test_model(self, model_path):
        """Test model"""
        logger.info("🧪 Testing model...")

        try:
            # Load model
            model = VisionEncoderDecoderModel.from_pretrained(model_path)
            tokenizer = AutoTokenizer.from_pretrained(f"{model_path}/tokenizer")

            model.to(self.device)
            model.eval()

            # Test generation
            pixel_values = torch.randn(1, 3, 384, 384).to(self.device)

            generation_config = {
                "max_length": 128,
                "num_beams": 4,
                "early_stopping": True,
                "do_sample": False,
                "pad_token_id": tokenizer.pad_token_id,
                "bos_token_id": tokenizer.bos_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "repetition_penalty": 1.2,
                "no_repeat_ngram_size": 2,
                "length_penalty": 1.0,
            }

            with torch.no_grad():
                generated_ids = model.generate(
                    pixel_values=pixel_values, **generation_config
                )

            generated_text = tokenizer.decode(
                generated_ids[0], skip_special_tokens=True
            )
            logger.info(f"Generated text: '{generated_text}'")

            # Check diversity
            tokens = generated_text.split()
            if len(tokens) > 0:
                diversity = len(set(tokens)) / len(tokens) if len(tokens) > 0 else 0
                if diversity > 0.5:
                    logger.info("✅ Model output shows good diversity")
                    return True
                else:
                    logger.warning("❌ Model output is too repetitive")
                    return False
            else:
                logger.warning("❌ Model generated empty output")
                return False

        except Exception as e:
            logger.error(f"Model test failed: {e}")
            return False

    # Thêm các method này vào class UnifiedTrOCRPhoBERTFixer

    def _apply_gradient_stabilization(self, model):
        """Apply comprehensive gradient stabilization techniques"""
        logger.info("🔧 Applying gradient stabilization...")

        # 1. Better cross-attention initialization với smaller scale
        self._better_cross_attention_init(model)

        # 2. Apply gradient clipping setup
        self._setup_gradient_clipping(model)

        # 3. Layer-wise learning rate scaling
        self._setup_layer_wise_lr(model)

        # 4. Add gradient monitoring hooks
        self._add_gradient_monitoring_hooks(model)

        logger.info("✅ Gradient stabilization applied")

    def _better_cross_attention_init(self, model):
        """Better initialization for cross-attention layers"""
        logger.info("🔧 Applying better cross-attention initialization...")

        try:
            if hasattr(model.decoder, "roberta") and hasattr(
                model.decoder.roberta, "encoder"
            ):
                for i, layer in enumerate(model.decoder.roberta.encoder.layer):
                    if hasattr(layer, "crossattention"):
                        # Smaller initialization scale for cross-attention
                        std = 0.01  # Reduced from 0.02

                        # Initialize với scale nhỏ hơn
                        for name, param in layer.crossattention.named_parameters():
                            if "weight" in name and param.dim() > 1:
                                # Sử dụng normal initialization với std nhỏ
                                nn.init.normal_(param, mean=0.0, std=std)
                            elif "bias" in name:
                                nn.init.zeros_(param)

                        # Initialize intermediate and output layers
                        if hasattr(layer, "intermediate_cross"):
                            nn.init.normal_(
                                layer.intermediate_cross.dense.weight, mean=0.0, std=std
                            )
                            nn.init.zeros_(layer.intermediate_cross.dense.bias)

                        if hasattr(layer, "output_cross"):
                            nn.init.normal_(
                                layer.output_cross.dense.weight, mean=0.0, std=std
                            )
                            nn.init.zeros_(layer.output_cross.dense.bias)

                        logger.info(f"✅ Better initialized cross-attention layer {i}")

            # Better LM head initialization
            if hasattr(model.decoder, "lm_head"):
                lm_head = model.decoder.lm_head
                if hasattr(lm_head, "decoder"):
                    # Smaller scale for large vocabulary
                    vocab_size = lm_head.decoder.weight.size(0)
                    std = 0.01 if vocab_size > 10000 else 0.02

                    nn.init.normal_(lm_head.decoder.weight, mean=0.0, std=std)
                    if lm_head.decoder.bias is not None:
                        nn.init.zeros_(lm_head.decoder.bias)

                    logger.info(f"✅ Better initialized LM head with std={std}")

        except Exception as e:
            logger.error(f"Better cross-attention initialization failed: {e}")

    def _setup_gradient_clipping(self, model):
        """Setup gradient clipping parameters"""
        logger.info("🔧 Setting up gradient clipping...")

        # Add gradient clipping config to model
        if not hasattr(model.config, "gradient_clip_val"):
            model.config.gradient_clip_val = 1.0  # Clip gradients at 1.0

        if not hasattr(model.config, "gradient_clip_algorithm"):
            model.config.gradient_clip_algorithm = "norm"  # Use norm-based clipping

        logger.info(f"✅ Gradient clipping set to {model.config.gradient_clip_val}")

    def _setup_layer_wise_lr(self, model):
        """Setup layer-wise learning rate scaling"""
        logger.info("🔧 Setting up layer-wise learning rate...")

        # Tag layers for different learning rates
        encoder_layers = []
        decoder_layers = []
        cross_attention_layers = []
        lm_head_layers = []

        # Collect encoder layers
        if hasattr(model.encoder, "encoder") and hasattr(
            model.encoder.encoder, "layer"
        ):
            encoder_layers.extend(model.encoder.encoder.layer)

        # Collect decoder layers
        if hasattr(model.decoder, "roberta") and hasattr(
            model.decoder.roberta, "encoder"
        ):
            for layer in model.decoder.roberta.encoder.layer:
                decoder_layers.append(layer)
                if hasattr(layer, "crossattention"):
                    cross_attention_layers.append(layer.crossattention)

        # Collect LM head
        if hasattr(model.decoder, "lm_head"):
            lm_head_layers.append(model.decoder.lm_head)

        # Store layer groups in model config for training script
        model.config.layer_groups = {
            "encoder_layers": len(encoder_layers),
            "decoder_layers": len(decoder_layers),
            "cross_attention_layers": len(cross_attention_layers),
            "lm_head_layers": len(lm_head_layers),
        }

        # Suggested learning rate multipliers
        model.config.lr_multipliers = {
            "encoder": 0.1,  # Encoder: 10% of base LR (pretrained)
            "decoder": 0.5,  # Decoder: 50% of base LR
            "cross_attention": 1.0,  # Cross-attention: full LR (new layers)
            "lm_head": 1.0,  # LM head: full LR
        }

        logger.info("✅ Layer-wise learning rate setup completed")

    def _add_gradient_monitoring_hooks(self, model):
        """Add hooks to monitor gradients during training"""
        logger.info("🔧 Adding gradient monitoring hooks...")

        def gradient_monitor_hook(module, grad_input, grad_output):
            """Hook để monitor gradients"""
            if grad_output is not None and len(grad_output) > 0:
                for i, grad in enumerate(grad_output):
                    if grad is not None:
                        grad_norm = grad.norm()
                        if grad_norm > 10.0:  # Log high gradients
                            logger.warning(
                                f"High gradient detected in {module.__class__.__name__}: {grad_norm:.4f}"
                            )

        # Add hooks to critical layers
        if hasattr(model.decoder, "roberta"):
            model.decoder.roberta.register_backward_hook(gradient_monitor_hook)

        if hasattr(model.decoder, "lm_head"):
            model.decoder.lm_head.register_backward_hook(gradient_monitor_hook)

        logger.info("✅ Gradient monitoring hooks added")

    def create_training_config(self):
        """Create optimized training configuration"""
        logger.info("📋 Creating optimized training configuration...")

        training_config = {
            # Learning rate settings
            "learning_rate": 1e-4,  # Reduced from typical 5e-4
            "warmup_steps": 1000,
            "lr_scheduler_type": "cosine_with_restarts",
            "weight_decay": 0.01,
            # Gradient settings
            "max_grad_norm": 1.0,  # Gradient clipping
            "gradient_accumulation_steps": 4,
            # Training stability
            "fp16": True,  # Mixed precision
            "dataloader_pin_memory": True,
            "dataloader_num_workers": 4,
            # Batch size (adjust based on GPU memory)
            "per_device_train_batch_size": 4,
            "per_device_eval_batch_size": 8,
            # Evaluation and saving
            "eval_steps": 500,
            "save_steps": 1000,
            "save_total_limit": 3,
            "evaluation_strategy": "steps",
            "save_strategy": "steps",
            # Early stopping
            "early_stopping_patience": 5,
            "early_stopping_threshold": 0.001,
            # Logging
            "logging_steps": 100,
            "logging_dir": "./logs",
            # Generation config
            "generation_max_length": 128,
            "generation_num_beams": 4,
            "generation_early_stopping": True,
        }

        return training_config

    def create_optimizer_config(self, model):
        """Create optimized optimizer configuration with layer-wise LR"""
        logger.info("⚙️ Creating optimizer configuration...")

        # Get layer groups
        encoder_params = []
        decoder_params = []
        cross_attention_params = []
        lm_head_params = []

        # Collect parameters by layer type
        for name, param in model.named_parameters():
            if "encoder" in name:
                encoder_params.append(param)
            elif "crossattention" in name or "cross" in name:
                cross_attention_params.append(param)
            elif "lm_head" in name:
                lm_head_params.append(param)
            else:
                decoder_params.append(param)

        # Base learning rate
        base_lr = 1e-4

        # Parameter groups with different learning rates
        param_groups = [
            {
                "params": encoder_params,
                "lr": base_lr * 0.1,  # Lower LR for pretrained encoder
                "weight_decay": 0.01,
            },
            {
                "params": decoder_params,
                "lr": base_lr * 0.5,  # Medium LR for decoder
                "weight_decay": 0.01,
            },
            {
                "params": cross_attention_params,
                "lr": base_lr * 1.0,  # Full LR for new cross-attention
                "weight_decay": 0.01,
            },
            {
                "params": lm_head_params,
                "lr": base_lr * 1.0,  # Full LR for LM head
                "weight_decay": 0.01,
            },
        ]

        optimizer_config = {
            "optimizer_class": "AdamW",
            "param_groups": param_groups,
            "betas": (0.9, 0.999),
            "eps": 1e-8,
            "amsgrad": False,
        }

        logger.info(f"✅ Created {len(param_groups)} parameter groups")
        return optimizer_config


def main():
    """Main function để chạy fixer"""
    import argparse

    parser = argparse.ArgumentParser(description="TrOCR PhoBERT Model Fixer")
    parser.add_argument(
        "--mode",
        choices=["create", "fix"],
        default="create",
        help="Mode: create new model or fix existing model",
    )
    parser.add_argument(
        "--existing_model", type=str, help="Path to existing model (for fix mode)"
    )
    parser.add_argument(
        "--output", type=str, default="fixed_trocr_phobert_v2", help="Output path"
    )

    args = parser.parse_args()

    if args.mode == "create":
        # Create new model
        fixer = UnifiedTrOCRPhoBERTFixer()
        model, tokenizer, processor = fixer.create_new_model(args.output)
        success = fixer.test_model(args.output)

    elif args.mode == "fix":
        if not args.existing_model:
            logger.error("❌ Please provide --existing_model for fix mode")
            return

        # Fix existing model
        fixer = UnifiedTrOCRPhoBERTFixer(existing_model_path=args.existing_model)
        success = fixer.fix_existing_model(args.output)
        if success:
            success = fixer.test_model(args.output)

    if success:
        print("🎉 Model processing completed successfully!")
        print(f"📁 Model saved to: {args.output}")
        print(f"📁 Tokenizer saved to: {args.output}/tokenizer")
        print(f"📁 Processor saved to: {args.output}/processor")
    else:
        print("❌ Model processing failed, please check the logs")


if __name__ == "__main__":
    main()
