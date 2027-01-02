"""
MedRef LLM Providers Module
Integrates Groq, Gemini, and MedGemma providers behind the common LLMProviderProtocol interface.
Enforces the centralized ConversationPipeline preprocessing gatekeeper before every API request to guarantee
no invalid conversation payload (such as ending with a model turn) reaches downstream LLM services.
"""

from typing import List, Dict, Any, Optional
from groq import Groq
from app.domain.interfaces import LLMProviderProtocol
from app.infrastructure.conversation_pipeline import ConversationPipeline, PipelineResult


class GroqProvider(LLMProviderProtocol):
    """
    Implementation of the LLMProviderProtocol using Groq API.
    Optimized for speed during development.
    """
    def __init__(self, api_key: str, model_name: str = "openai/gpt-oss-120b"):
        # No SDK retries: the loop below decides between waiting and the next model
        self.client = Groq(api_key=api_key, max_retries=0)
        self.model_name = model_name

    def generate(self, prompt: str) -> str:
        messages = [
            {"role": "system", "content": "You are MedRef, a highly strict Clinical Reference Assistant. Never repeat sentences in a loop."},
            {"role": "user", "content": prompt}
        ]
        return self.generate_chat(messages)

    def generate_chat(self, messages: List[Dict[str, str]], session_id: Optional[str] = None) -> str:
        import time
        import re
        import groq

        # Centralized Conversation Pipeline Processing Gatekeeper
        pipeline_res: PipelineResult = ConversationPipeline.process(messages, provider="groq", session_id=session_id)
        sanitized_messages = pipeline_res.processed_messages

        # Model cascade order for rate limit & deprecation failover (https://console.groq.com/docs/deprecations)
        models_to_try = [self.model_name, "openai/gpt-oss-120b", "openai/gpt-oss-20b"]
        models_to_try = list(dict.fromkeys(models_to_try))

        last_exception = None

        for model_choice in models_to_try:
            retries = 0
            max_retries = 3

            while retries < max_retries:
                try:
                    chat_completion = self.client.chat.completions.create(
                        messages=sanitized_messages,
                        model=model_choice,
                        temperature=0.0,  # Zero hallucination tolerance
                        extra_body={"reasoning_effort": "low", "include_reasoning": False},
                    )
                    content = chat_completion.choices[0].message.content
                    if not (content or "").strip():
                        raise RuntimeError("empty answer")
                    # gpt-oss may cite as 【1】 or 【1†source】; the citation checks read [1]
                    content = re.sub(r"【(\d+)[^】]*】", r"[\1]", content)
                    # It also writes "Co\u2011Administration Risks", a heading the website would not find
                    return content.replace("\u2011", "-").replace("\u202f", " ")
                except groq.RateLimitError as e:
                    last_exception = e
                    wait_time = float(e.response.headers.get("retry-after") or 5.0)

                    # If wait time is manageable (<= 8s), wait and retry same model
                    if wait_time <= 8.0:
                        print(f"\n[RateLimit] Groq model '{model_choice}' rate limited. Waiting {wait_time:.2f}s before retry...")
                        time.sleep(wait_time + 0.5)
                        retries += 1
                    else:
                        # Otherwise break loop and cascade immediately to next model in list
                        print(f"\n[RateLimit Failover] Model '{model_choice}' wait time ({wait_time:.1f}s) too high. Cascading to next model...")
                        break
                except Exception as e:
                    last_exception = e
                    msg = str(e)
                    # For any decommissioned, 400, 404, or unhandled exception, cascade to next model
                    print(f"\n[Model Failover] Model '{model_choice}' error ({msg[:60]}). Cascading to next model...")
                    break

        # If all Groq models exhausted, attempt Gemini failover if key exists
        import os
        gemini_key = os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", ""))
        if gemini_key:
            try:
                print("\n[Model Failover] No Groq model answered. Failing over to Google Gemini Provider...")
                gemini_provider = GeminiProvider(api_key=gemini_key)
                return gemini_provider.generate_chat(messages, session_id=session_id)
            except Exception as gem_err:
                print(f"[RateLimit Failover Error] Gemini failover failed: {gem_err}")

        raise RuntimeError(f"No AI model answered. Last error: {last_exception}")



class GeminiProvider(LLMProviderProtocol):
    """
    Production-grade Google Gemini LLM Provider integration.
    Fully compliant with Google Gemini API turn discipline (strictly ending with a 'user' turn).
    """
    def __init__(self, api_key: str, model_name: str = "gemini-flash-latest"):
        self.api_key = api_key
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                self._model = genai.GenerativeModel(self.model_name)
            except ImportError:
                raise RuntimeError("google-generativeai package is not installed. Install via pip install google-generativeai.")
        return self._model

    def generate(self, prompt: str) -> str:
        messages = [
            {"role": "user", "content": prompt}
        ]
        return self.generate_chat(messages)

    def generate_chat(self, messages: List[Dict[str, str]], session_id: Optional[str] = None) -> str:
        # Centralized Conversation Pipeline Processing Gatekeeper for Gemini
        pipeline_res: PipelineResult = ConversationPipeline.process(messages, provider="gemini", session_id=session_id)
        sanitized_messages = pipeline_res.processed_messages

        # Format messages for Gemini SDK (contents format)
        gemini_contents = []
        for msg in sanitized_messages:
            role = "user" if msg["role"] in ("user", "system") else "model"
            gemini_contents.append({"role": role, "parts": [msg["content"]]})

        model = self._get_model()
        response = model.generate_content(gemini_contents)
        return response.text


class MedGemmaProvider(LLMProviderProtocol):
    """
    Target production medical model (Placeholder for Phase 1).
    Ensures architecture is ready for swapping.
    """
    def __init__(self):
        pass
    
    def generate(self, prompt: str) -> str:
        raise NotImplementedError("MedGemma integration deferred to production phase.")
