"""
watsonx_client.py
-----------------
IBM watsonx.ai / IBM Granite model integration.
Uses the ibm-watsonx-ai SDK.  Falls back to a structured mock response
when credentials are not configured so the rest of the app still works.
"""

import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Try to import the IBM watsonx SDK; degrade gracefully if not installed
# ---------------------------------------------------------------------------
try:
    from ibm_watsonx_ai import APIClient, Credentials
    from ibm_watsonx_ai.foundation_models import ModelInference
    from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams

    _SDK_AVAILABLE = True
except ImportError:
    _SDK_AVAILABLE = False
    logger.warning(
        "ibm-watsonx-ai SDK not installed. Using mock responses. "
        "Install with: pip install ibm-watsonx-ai"
    )

# ---------------------------------------------------------------------------
# IBM Granite model IDs available on watsonx.ai
# ---------------------------------------------------------------------------
GRANITE_MODELS = {
    "granite_13b_chat":   "ibm/granite-13b-chat-v2",
    "granite_13b_instruct": "ibm/granite-13b-instruct-v2",
    "granite_3_8b":       "ibm/granite-3-8b-instruct",
    "granite_3_2b":       "ibm/granite-3-2b-instruct",
}

# Default model to use
DEFAULT_MODEL = GRANITE_MODELS["granite_3_8b"]


class WatsonxClient:
    """
    Wraps IBM watsonx.ai model inference for the Smart Farming Agent.
    """

    def __init__(self):
        self._api_key    = os.getenv("WATSONX_API_KEY", "")
        self._project_id = os.getenv("WATSONX_PROJECT_ID", "")
        self._url        = os.getenv(
            "WATSONX_URL", "https://us-south.ml.cloud.ibm.com"
        )
        self._model_id   = os.getenv("WATSONX_MODEL_ID", DEFAULT_MODEL)
        self._client: Optional[object] = None
        self._model:  Optional[object] = None
        self._ready  = False

        if _SDK_AVAILABLE and self._api_key and self._project_id:
            self._init_client()

    def _init_client(self):
        """Initialise the watsonx.ai client and model inference object."""
        try:
            creds = Credentials(
                url=self._url,
                api_key=self._api_key,
            )
            self._client = APIClient(creds)
            self._model = ModelInference(
                model_id=self._model_id,
                api_client=self._client,
                project_id=self._project_id,
            )
            self._ready = True
            logger.info("watsonx.ai client initialised — model: %s", self._model_id)
        except Exception as exc:
            logger.error("Failed to initialise watsonx client: %s", exc)
            self._ready = False

    # -----------------------------------------------------------------------
    # Core generation method
    # -----------------------------------------------------------------------
    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        stop_sequences: Optional[list] = None,
    ) -> str:
        """
        Send a prompt to IBM Granite and return the generated text.
        Falls back to a mock response when the SDK / credentials are absent.
        """
        if self._ready and self._model:
            return self._call_watsonx(prompt, max_tokens, temperature, stop_sequences)
        return self._mock_response(prompt)

    def _call_watsonx(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        stop_sequences: Optional[list],
    ) -> str:
        params = {
            GenParams.MAX_NEW_TOKENS: max_tokens,
            GenParams.TEMPERATURE:    temperature,
            GenParams.DECODING_METHOD: "greedy" if temperature == 0 else "sample",
        }
        if stop_sequences:
            params[GenParams.STOP_SEQUENCES] = stop_sequences

        try:
            response = self._model.generate_text(prompt=prompt, params=params)
            return response.strip()
        except Exception as exc:
            logger.error("watsonx generate error: %s", exc)
            return f"[watsonx error] {exc}"

    # -----------------------------------------------------------------------
    # Mock response — structured answer used when credentials are missing
    # -----------------------------------------------------------------------
    @staticmethod
    def _mock_response(prompt: str) -> str:
        prompt_lower = prompt.lower()

        if any(w in prompt_lower for w in ["fertilizer", "nutrient", "npk"]):
            return (
                "**Fertilizer Recommendation (Demo Mode)**\n\n"
                "Based on typical crop needs, apply NPK 20-20-20 at 250 kg/ha "
                "at sowing. Top-dress with urea (46% N) at 60 DAS for "
                "nitrogen-hungry crops. Complement with 10 t/ha FYM to improve "
                "soil organic matter. Adjust rates after soil test results."
            )
        if any(w in prompt_lower for w in ["pest", "disease", "insect", "blight", "rust"]):
            return (
                "**Pest / Disease Management (Demo Mode)**\n\n"
                "Integrated Pest Management (IPM) approach recommended:\n"
                "1. Scout fields twice weekly.\n"
                "2. Use resistant varieties where available.\n"
                "3. Release natural enemies (Trichogramma, ladybirds).\n"
                "4. Apply propiconazole 25 EC for fungal diseases.\n"
                "5. Use imidacloprid 17.8 SL for sucking pests at threshold levels."
            )
        if any(w in prompt_lower for w in ["irrigation", "water", "schedule"]):
            return (
                "**Irrigation Schedule (Demo Mode)**\n\n"
                "Apply irrigation at critical growth stages:\n"
                "• Wheat: 21, 45, 65, 85 days after sowing.\n"
                "• Rice: transplanting, tillering, panicle initiation, milking.\n"
                "• Maize: 10, 30, 50, 70 DAS.\n"
                "Maintain soil moisture above 50% field capacity. "
                "Drip irrigation saves up to 50% water."
            )
        if any(w in prompt_lower for w in ["market", "price", "demand"]):
            return (
                "**Market Outlook (Demo Mode)**\n\n"
                "Global grain prices remain elevated due to supply constraints. "
                "Consider forward contracts to lock in favourable prices. "
                "Monitor USDA WASDE and FAO Food Price Index monthly. "
                "Domestic minimum support prices (MSP) provide a price floor."
            )
        # Default farming answer
        return (
            "**Smart Farming Advice (Demo Mode)**\n\n"
            "I'm your AI farming assistant powered by IBM Granite. "
            "Ask me about crop management, fertilizers, pests, irrigation, "
            "market prices, or government advisories. "
            "Connect IBM watsonx credentials in .env for full AI responses."
        )


# Module-level singleton
watsonx = WatsonxClient()
