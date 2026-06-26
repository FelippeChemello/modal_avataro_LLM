from pathlib import Path
import json
import re
from json import JSONDecodeError
from typing import Any

import modal

APP_NAME = "gemma-llm"
MODEL_ID = "google/gemma-4-E4B-it"
HF_CACHE_DIR = "/cache"
FLASH_ATTN_WHEEL = "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
MAX_RESPONSE_PARSE_RETRIES = 5

hf_cache = modal.Volume.from_name("hf_hub_cache", create_if_missing=True)

def download_models() -> None:
    from huggingface_hub import snapshot_download

    print(f"Downloading {MODEL_ID}...")
    snapshot_download(MODEL_ID, cache_dir=HF_CACHE_DIR)


image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04",
        add_python="3.12",
    )
    .uv_pip_install(
        "torch==2.9.1+cu128",
        "torchvision",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .uv_pip_install(
        "transformers",
        "accelerate",
        "huggingface-hub",
        "safetensors",
        "pillow",
        "setuptools",
        "wheel",
        "cbor2",
        "jsonschema",
    )
    .uv_pip_install(FLASH_ATTN_WHEEL, extra_options="--no-deps")
    .env(
        {
            "HF_HOME": HF_CACHE_DIR,
            "HF_HUB_CACHE": HF_CACHE_DIR,
            "HF_XET_HIGH_PERFORMANCE": "1",
        }
    )
    .run_function(
        download_models,
        volumes={HF_CACHE_DIR: hf_cache},
        timeout=60 * 60,
    )
)

app = modal.App(APP_NAME)

with image.imports():
    import flash_attn
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, AutoModelForCausalLM

def build_structured_system_prompt(system_prompt: str, output_schema: dict[str, Any]) -> str:
    return f"""
{system_prompt}

You must respond ONLY with a valid JSON object matching this JSON Schema.

Rules:
- Do not include markdown.
- Do not include code fences.
- Do not include explanations outside the JSON.
- Do not include comments.
- Use double quotes for all JSON keys and string values.
- Always include all required fields.

JSON Schema:
{json.dumps(output_schema, ensure_ascii=False)}
""".strip()


def extract_json_from_text(text: str) -> Any:
    text = text.strip()

    # Remove ```json ... ``` if the model ignores the instruction.
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except JSONDecodeError:
        starts = [idx for idx in [text.find("{"), text.find("[")] if idx != -1]
        if not starts:
            raise ValueError(f"No JSON object found in model output: {text[:500]}")

        start = min(starts)
        decoder = json.JSONDecoder()
        parsed, _ = decoder.raw_decode(text[start:])
        return parsed


def get_assistant_content(parsed_response: Any) -> str:
    if isinstance(parsed_response, dict):
        content = parsed_response.get("content")
        if isinstance(content, str):
            return content

        return json.dumps(parsed_response, ensure_ascii=False)

    if isinstance(parsed_response, str):
        return parsed_response

    return json.dumps(parsed_response, ensure_ascii=False)

@app.cls(
    image=image,
    gpu="L4",
    timeout=60 * 60,
    volumes={HF_CACHE_DIR: hf_cache},
)
class Model:
    @modal.enter()
    def load(self) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("FlashAttention 2 requires a GPU; none found.")

        major, minor = torch.cuda.get_device_capability()
        if major < 8:
            raise RuntimeError(
                "FlashAttention 2 requires an Ampere-or-newer GPU; "
                f"found compute capability {major}.{minor}."
            )

        print(
            f"Loading {MODEL_ID} on {torch.cuda.get_device_name()} with "
            f"flash-attn {flash_attn.__version__}"
        )

        model_path = snapshot_download(
            MODEL_ID,
            cache_dir=HF_CACHE_DIR,
        )

        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype="auto",
            device_map="auto",
        )

    @modal.method()
    def generate(
        self,
        system_prompt: str,
        text: str,
        output_schema: dict | None = None,
    ) -> dict:
        from jsonschema import validate, ValidationError

        final_system_prompt = (
            build_structured_system_prompt(system_prompt, output_schema)
            if output_schema
            else system_prompt
        )

        messages = [
            {"role": "system", "content": final_system_prompt},
            {"role": "user", "content": text},
        ]

        last_response_error: Exception | None = None

        for attempt in range(MAX_RESPONSE_PARSE_RETRIES + 1):
            prompt = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )

            inputs = self.processor(text=prompt, return_tensors="pt").to(self.model.device)
            input_len = inputs["input_ids"].shape[-1]

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=16384,
                do_sample=False,
            )

            raw_response = self.processor.decode(
                outputs[0][input_len:],
                skip_special_tokens=False,
            )

            print(f"Raw response attempt {attempt + 1}: \n\n{raw_response}\n\n")

            try:
                parsed_response = self.processor.parse_response(raw_response)

                if not output_schema:
                    return {
                        "raw": raw_response,
                        "parsed": parsed_response,
                        "structured": None,
                    }

                content = get_assistant_content(parsed_response)
                structured = extract_json_from_text(content)

                if output_schema:
                    validate(instance=structured, schema=output_schema)
            except (JSONDecodeError, ValueError, ValidationError) as exc:
                last_response_error = exc
                if attempt >= MAX_RESPONSE_PARSE_RETRIES:
                    break

                print(f"Response parse/validation failed on attempt {attempt + 1}: {exc}")
                messages.extend(
                    [
                        {"role": "assistant", "content": raw_response},
                        {
                            "role": "user",
                            "content": (
                                "Your previous response could not be parsed or validated. "
                                f"Error: {exc}. "
                                "Respond again with only a valid response."
                            ),
                        },
                    ]
                )
                continue

            return {
                "raw": raw_response,
                "parsed": parsed_response,
                "structured": structured,
            }

        raise ValueError(
            "Model response could not be parsed or validated after "
            f"{MAX_RESPONSE_PARSE_RETRIES} retries: {last_response_error}"
        )

@app.local_entrypoint()
def main(
    system_prompt: str = "You are a helpful assistant.",
    input_text: str = "Explique em 3 pontos o que é Node.js.",
) -> None:
    output_schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "summary": {"type": "string"},
            "points": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 3,
                "maxItems": 3,
            },
        },
        "required": ["title", "summary", "points"],
        "additionalProperties": False,
    }

    response = Model().generate.remote(
        system_prompt,
        input_text,
        output_schema,
    )

    print(json.dumps(response, ensure_ascii=False, indent=2))
    
