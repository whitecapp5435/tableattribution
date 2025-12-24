import time
import os
import openai
from openai import OpenAI
from google import genai
from pathlib import Path


def _load_dotenv_from_root():
	"""
	Lightweight .env loader (KEY=VALUE per line) at repo root.
	Only sets variables that are not already present in os.environ.
	"""
	try:
		root = Path(__file__).resolve().parents[1]
		env_path = root / ".env"
		if not env_path.exists():
			return
		for raw in env_path.read_text(encoding="utf-8").splitlines():
			line = raw.strip()
			if not line or line.startswith("#") or "=" not in line:
				continue
			key, value = line.split("=", 1)
			key = key.strip()
			value = value.strip().strip('"').strip("'")
			if key and key not in os.environ:
				os.environ[key] = value
	except Exception:
		return


_load_dotenv_from_root()


def _require_env(name: str) -> str:
	api_key = os.getenv(name)
	if not api_key:
		raise RuntimeError(f"Missing required environment variable: {name}")
	return api_key


class Call_OpenAI:
	def __init__(self, model: str = "gpt-4o"):
		self.count = 0
		self.model = model
		api_key = _require_env("OPENAI_API_KEY")
		self.client = OpenAI(api_key=api_key)
		self.total_input_tokens = 0
		self.total_output_tokens = 0
		self.total_tokens = 0

	def __repr__(self) -> str:
		return (
			f"Model: {self.model}, Api Calls: {self.count}, "
			f"Input Tokens: {self.total_input_tokens}, "
			f"Output Tokens: {self.total_output_tokens}, "
			f"Total Tokens: {self.total_tokens}"
		)

	def call(self, prompt: str) -> str:
		try:
			completion = self.client.chat.completions.create(
				model=self.model,
				messages=[
					{
						"role": "developer",
						"content": "You are a helpful, instruction-following assistant.",
					},
					{"role": "user", "content": prompt},
				],
			)
			usage = completion.usage
			if usage is not None:
				self.total_input_tokens += usage.prompt_tokens
				self.total_output_tokens += usage.completion_tokens
				self.total_tokens += usage.total_tokens
				print(
					f"API Call #{self.count + 1} - Input: {usage.prompt_tokens}, "
					f"Output: {usage.completion_tokens}, Total: {usage.total_tokens} tokens"
				)
			self.count += 1
			return completion.choices[0].message.content.strip()
		except Exception as e:
			print(f"An unexpected error occurred: {e}")
			raise


class Call_Gemini:
	def __init__(self, model_name: str = "gemini-2.0-flash-exp"):
		keys_env = os.getenv("GEMINI_API_KEYS") or os.getenv("GEMINI_API_KEY")
		if not keys_env:
			raise RuntimeError("Set GEMINI_API_KEYS (comma-separated) or GEMINI_API_KEY for Gemini access")
		self.gemini_api_keys = [k.strip() for k in keys_env.split(",") if k.strip()]

		self.model = model_name
		self.count = 0
		self.total_input_tokens = 0
		self.total_output_tokens = 0
		self.total_tokens = 0

	def __repr__(self) -> str:
		return (
			f"Model: {self.model}, Api Calls: {self.count}, "
			f"Input Tokens: {self.total_input_tokens}, "
			f"Output Tokens: {self.total_output_tokens}, "
			f"Total Tokens: {self.total_tokens}"
		)

	def call(self, prompt: str) -> str:
		n = len(self.gemini_api_keys)
		generation_config = {
			"temperature": 0.01,
			"max_output_tokens": 1024,
			"response_mime_type": "text/plain",
		}
		api_key = self.gemini_api_keys[self.count % n]
		client = genai.Client(api_key=api_key)
		local = 0
		while True:
			try:
				response = client.models.generate_content(
					model=self.model,
					contents=prompt,
					config=generation_config,
				)
				self.count += 1
				break
			except Exception:
				local += 1
				api_key = self.gemini_api_keys[local % n]
				client = genai.Client(api_key=api_key)
				time.sleep(1)

		self.total_input_tokens += response.usage_metadata.prompt_token_count
		self.total_output_tokens += response.usage_metadata.candidates_token_count
		self.total_tokens = self.total_input_tokens + self.total_output_tokens
		print(
			f"API Call #{self.count} - Tokens- Input: {response.usage_metadata.prompt_token_count}, "
			f"Output: {response.usage_metadata.candidates_token_count}"
		)
		return response.text.strip()


class Call_DeepSeek:
	def __init__(self, model: str = "deepseek-ai/DeepSeek-R1-Distill-Llama-70B"):
		self.count = 0
		self.model = model
		api_key = os.getenv("DEEPINFRA_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
		if not api_key:
			raise RuntimeError("Set DEEPINFRA_API_KEY or DEEPSEEK_API_KEY for DeepSeek/DeepInfra access")
		openai.api_base = "https://api.deepinfra.com/v1/openai"
		openai.api_key = api_key
		self.client = OpenAI(base_url="https://api.deepinfra.com/v1/openai", api_key=api_key)

	def __repr__(self) -> str:
		return f"Model: {self.model}, Api Calls: {self.count}"

	def call(self, prompt: str) -> str:
		try:
			response = self.client.chat.completions.create(
				model="meta-llama/Llama-3.3-70B-Instruct",
				messages=[
					{
						"role": "system",
						"content": "You are an expert at instruction-following. Just output the final answer, nothing else.",
					},
					{"role": "user", "content": prompt},
				],
				max_tokens=512,
				temperature=0.01,
			)
			self.count += 1
			return response.choices[0].message.content.strip()
		except Exception as e:
			print(e)
			raise

		
