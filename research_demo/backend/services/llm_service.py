"""
LLM Service for autonomous vehicle decision-making
Supports OpenAI GPT-4, Anthropic Claude, and Google Gemini
"""

import asyncio
import json
import logging
import os
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class LLMService:
    """
    Service for LLM-based decision making

    Supports:
    - OpenAI GPT-4 family
    - Anthropic Claude 3 family
    - Google Gemini family
    """

    def __init__(self, config):
        self.config = config
        self._openai_client = None
        self._anthropic_client = None
        self._google_client = None
        self._deepseek_client = None

        self._init_clients()

    def _init_clients(self):
        """Initialize API clients"""

        # OpenAI
        if self.config.openai_api_key:
            try:
                from openai import AsyncOpenAI

                self._openai_client = AsyncOpenAI(api_key=self.config.openai_api_key)
                logger.info("OpenAI client initialized")
            except ImportError:
                logger.warning("OpenAI package not installed")

        # Anthropic
        if self.config.anthropic_api_key:
            try:
                from anthropic import AsyncAnthropic

                self._anthropic_client = AsyncAnthropic(
                    api_key=self.config.anthropic_api_key
                )
                logger.info("Anthropic client initialized")
            except ImportError:
                logger.warning("Anthropic package not installed")

        # Google
        if self.config.google_api_key:
            try:
                import google.generativeai as genai

                genai.configure(api_key=self.config.google_api_key)
                self._google_client = genai
                logger.info("Google Gemini client initialized")
            except ImportError:
                logger.warning("Google GenAI package not installed")

        # DeepSeek
        if self.config.deepseek_api_key:
            try:
                from openai import AsyncOpenAI

                self._deepseek_client = AsyncOpenAI(
                    api_key=self.config.deepseek_api_key,
                    base_url="https://api.deepseek.com",
                )
                logger.info("DeepSeek client initialized")
            except ImportError:
                logger.warning("OpenAI package not installed (required for DeepSeek)")

    async def get_decision(
        self,
        prompt: str,
        model: str,
    ) -> Dict[str, Any]:
        """
        Get decision from specified LLM

        Args:
            prompt: Decision prompt with vehicle states
            model: Model identifier

        Returns:
            Parsed decision dictionary
        """

        if model.startswith("gpt"):
            return await self._get_openai_decision(prompt, model)
        elif model.startswith("claude"):
            return await self._get_anthropic_decision(prompt, model)
        elif model.startswith("gemini"):
            return await self._get_gemini_decision(prompt, model)
        elif model.startswith("deepseek"):
            return await self._get_deepseek_decision(prompt, model)
        else:
            raise ValueError(f"Unknown model: {model}")

    async def _get_openai_decision(
        self,
        prompt: str,
        model: str,
    ) -> Dict[str, Any]:
        """Get decision from OpenAI"""

        if not self._openai_client:
            raise RuntimeError("OpenAI client not initialized")

        response = await self._openai_client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are an AI coordinator for autonomous vehicles. Respond only with valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content
        return json.loads(content)

    async def _get_anthropic_decision(
        self,
        prompt: str,
        model: str,
    ) -> Dict[str, Any]:
        """Get decision from Anthropic Claude"""

        if not self._anthropic_client:
            raise RuntimeError("Anthropic client not initialized")

        # Map model names - Updated December 2025
        model_map = {
            "claude-opus-4.5": "claude-opus-4-5-20251201",
            "claude-sonnet-4.5": "claude-sonnet-4-5-20251201",
            # Legacy models
            "claude-3-5-sonnet": "claude-3-5-sonnet-20241022",
            "claude-3-opus": "claude-3-opus-20240229",
            "claude-3-haiku": "claude-3-haiku-20240307",
        }
        model_id = model_map.get(model, model)

        response = await self._anthropic_client.messages.create(
            model=model_id,
            max_tokens=self.config.max_tokens,
            messages=[{"role": "user", "content": prompt}],
            system="You are an AI coordinator for autonomous vehicles. Respond only with valid JSON.",
        )

        content = response.content[0].text

        # Extract JSON from response
        try:
            # Try direct parse
            return json.loads(content)
        except json.JSONDecodeError:
            # Try to find JSON in response
            import re

            json_match = re.search(r"\{[\s\S]*\}", content)
            if json_match:
                return json.loads(json_match.group())
            raise

    async def _get_gemini_decision(
        self,
        prompt: str,
        model: str,
    ) -> Dict[str, Any]:
        """Get decision from Google Gemini"""

        if not self._google_client:
            raise RuntimeError("Google Gemini client not initialized")

        # Map model names - Updated January 2026
        model_map = {
            # Gemini 3 Family (Latest)
            "gemini-3-pro": "gemini-3-pro-preview",
            "gemini-3-flash": "gemini-3-flash-preview",
            "gemini-3-flash-preview": "gemini-3-flash-preview",
            "gemini-3.0-flash": "gemini-3-flash-preview",
            # Gemini 2.5 Family
            "gemini-2.5-flash": "gemini-2.5-flash",
            "gemini-2.5-pro": "gemini-2.5-pro",
            # Legacy models
            "gemini-2.0-flash": "gemini-2.5-flash",  # Redirect to newer model
            "gemini-2.0-flash-exp": "gemini-2.5-flash",
            "gemini-1.5-pro": "gemini-2.5-pro",
            "gemini-1.5-flash": "gemini-2.5-flash",
        }
        model_id = model_map.get(model, model)

        model_instance = self._google_client.GenerativeModel(
            model_name=model_id,
            generation_config={
                "temperature": self.config.temperature,
                "max_output_tokens": self.config.max_tokens,
                "response_mime_type": "application/json",
            },
        )

        response = await asyncio.to_thread(model_instance.generate_content, prompt)

        content = response.text
        return json.loads(content)

    async def _get_deepseek_decision(
        self,
        prompt: str,
        model: str,
    ) -> Dict[str, Any]:
        """Get decision from DeepSeek"""

        if not self._deepseek_client:
            raise RuntimeError("DeepSeek client not initialized")

        response = await self._deepseek_client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are an AI coordinator for autonomous vehicles. Respond only with valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content
        return json.loads(content)

    async def cleanup(self):
        """Cleanup resources"""
        pass
