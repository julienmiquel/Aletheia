class WatermarkDetector:
    def __init__(self, method='KGW', model_name='facebook/opt-1.3b'):
        self.method = method
        self.model_name = model_name
        self._watermark_detector = None
        self._is_ready = False

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from markllm.watermark.auto_watermark import AutoWatermark
            from markllm.utils.transformers_config import TransformersConfig

            self.device = "cuda" if torch.cuda.is_available() else "cpu"

            # Note: This is an expensive operation and requires internet access to download the model if not cached.
            # In a production environment, this should be pre-loaded or handled asynchronously.
            # print(f"WatermarkDetector: Loading {self.method} detector with {self.model_name}...")

            # Lazy initialization setup, we don't load the massive models in __init__
            # to keep the startup time fast, unless specifically requested.
        except ImportError as e:
            # print(f"WatermarkDetector: Dependencies not found, functionality disabled. ({e})")
            pass

    def _initialize_detector(self):
        if self._is_ready:
            return True

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from markllm.watermark.auto_watermark import AutoWatermark
            from markllm.utils.transformers_config import TransformersConfig

            self.device = "cuda" if torch.cuda.is_available() else "cpu"

            transformers_config = TransformersConfig(
                model=AutoModelForCausalLM.from_pretrained(self.model_name).to(self.device),
                tokenizer=AutoTokenizer.from_pretrained(self.model_name),
                vocab_size=50272,
                device=self.device,
                max_new_tokens=200
            )

            self._watermark_detector = AutoWatermark.load(
                self.method,
                transformers_config=transformers_config
            )
            self._is_ready = True
            return True
        except Exception as e:
            # print(f"WatermarkDetector: Failed to initialize. ({e})")
            return False

    def detect(self, text):
        """
        Detects if text contains a watermark using the MarkLLM toolkit.
        """
        if not self._initialize_detector():
            return None

        try:
            result = self._watermark_detector.detect_watermark(text)
            return {
                'is_watermarked': result.get('is_watermarked', False),
                'score': result.get('score', 0.0) # z-score or similar
            }
        except Exception as e:
            # print(f"WatermarkDetector: Detection error. ({e})")
            return None