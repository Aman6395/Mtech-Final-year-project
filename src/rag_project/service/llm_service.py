
import logging
import httpx

logger = logging.getLogger(__name__)


class LLMService:

    def __init__(
        self,
        model_name: str,
        base_url: str,
        api_key: str | None = None
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

        if not self.model_name.strip():
            raise ValueError("Model name cannot be empty.")

        if not self.base_url.strip():
            raise ValueError("Base URL cannot be empty.")

        logger.info(
            "LLMService initialized with model: %s",
            self.model_name
        )

    async def generate(
        self,
        prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1024
    ) -> str:

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if not 0 <= temperature <= 2:
            raise ValueError("Temperature must be between 0 and 2.")

        if max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero.")

        headers = {
            "Content-Type": "application/json"
        }

        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "think": False,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:

                response = await client.post(
                    f"{self.base_url}/api/chat",
                    headers=headers,
                    json=payload
                )

                response.raise_for_status()

                result = response.json()

                content = result["message"]["content"]

                if not content or not content.strip():
                    raise ValueError(
                        "LLM returned an empty response."
                    )

                return content.strip()

        except httpx.HTTPStatusError:
            logger.exception(
                "LLM API returned an HTTP error."
            )
            raise

        except httpx.RequestError:
            logger.exception(
                "Failed to connect to the LLM server."
            )
            raise

        except (KeyError, IndexError, TypeError):
            logger.exception(
                "Unexpected LLM API response format."
            )
            raise
