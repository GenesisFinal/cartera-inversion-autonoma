"""Gemini LLM Client with structured JSON output and deterministic fallback."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional


class GeminiCouncilClient:
    """Optional Gemini 2.5 Flash reasoning layer; safely falls back if key/quota unavailable."""

    def __init__(self, model_name: str = "gemini-2.5-flash") -> None:
        self.api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        self.model_name = model_name
        self._client = None
        if self.api_key:
            try:
                from google import genai
                self._client = genai.Client(api_key=self.api_key)
            except Exception:
                self._client = None

    @property
    def is_available(self) -> bool:
        return self._client is not None

    def generate_json(self, system_prompt: str, user_payload: Dict[str, Any], timeout_s: int = 25) -> Optional[Dict[str, Any]]:
        """Invoke Gemini returning parsed JSON dict, or None on unavailability/failure."""
        if not self._client:
            return None
        try:
            prompt = (
                f"{system_prompt}\n\n"
                "Responde EXCLUSIVAMENTE un objeto JSON válido (sin markdown ni texto fuera del JSON).\n"
                f"DATOS:\n{json.dumps(user_payload, ensure_ascii=False, default=str)[:12000]}"
            )
            resp = self._client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config={"response_mime_type": "application/json", "temperature": 0.2},
            )
            txt = (resp.text or "").strip()
            if txt.startswith("```"):
                txt = txt.strip("`").replace("json\n", "", 1).strip()
            data = json.loads(txt)
            return data if isinstance(data, dict) else None
        except Exception:
            return None
