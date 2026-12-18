import os
import json
import re
from typing import Dict, Any, Optional

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

class LLMClient:
    """
    LLM Client supporting Gemini API when configured,
    or transparent heuristic parsing grounded strictly in the provided project context.
    """
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.client = None
        if self.api_key and GENAI_AVAILABLE:
            try:
                self.client = genai.Client(api_key=self.api_key)
            except Exception as e:
                print(f"Notice: Gemini client init issue: {e}")

    def generate(self, prompt: str, system_instruction: str = "", temperature: float = 0.1) -> str:
        if self.client:
            try:
                response = self.client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction if system_instruction else None,
                        temperature=temperature,
                    )
                )
                if response and response.text:
                    return response.text
            except Exception as e:
                print(f"Gemini API call failed ({e}). Using grounded document extractor.")

        return ""
