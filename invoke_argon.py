#!/usr/bin/env python3
"""
Argon Invocation Utility & Gemini 4 Frontier Gateway.
Routes surgical reasoning tasks directly to Gemini 4 Argon with minimal token usage.
Credentials loaded from ~/.config/gemini/api_key (mode 0600) or GEMINI_API_KEY env var.
"""

import sys
import os
import json
import argparse
import urllib.request
import urllib.error
from typing import Optional, Dict, Any, List

API_KEY_PATH = os.path.expanduser("~/.config/gemini/api_key")
DEFAULT_MODEL = os.getenv("ARGON_MODEL", "gemini-4-argon")
ENDPOINT = f"https://generativelanguage.googleapis.com/v1beta/models/{DEFAULT_MODEL}:generateContent"


def get_api_key() -> str:
    """Retrieve API key from env or ~/.config/gemini/api_key."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    if os.path.exists(API_KEY_PATH):
        try:
            with open(API_KEY_PATH, "r", encoding="utf-8") as f:
                key = f.read().strip()
                if key:
                    return key
        except Exception as e:
            sys.stderr.write(f"Error reading {API_KEY_PATH}: {e}\n")
    raise ValueError(
        f"Gemini API key not found. Ensure GEMINI_API_KEY is set or saved in {API_KEY_PATH}"
    )


def extract_model_text(candidate: Dict[str, Any]) -> str:
    """Safely extract and concatenate visible text parts, skipping internal thought blocks."""
    parts = candidate.get("content", {}).get("parts", [])
    text_chunks = [p["text"] for p in parts if "text" in p and not p.get("thought", False)]
    return "".join(text_chunks)


def call_argon_conversation(
    contents: List[Dict[str, Any]],
    system_instruction: Optional[str] = None,
    max_output_tokens: int = 8192,
    temperature: float = 0.7,
) -> Dict[str, Any]:
    """Execute multi-turn generateContent against Gemini 4 Argon endpoint."""
    api_key = get_api_key()
    url = ENDPOINT

    payload: Dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        }
    }

    if system_instruction:
        payload["systemInstruction"] = {
            "parts": [{"text": system_instruction.strip()}]
        }

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body)
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Argon API HTTP Error {e.code}: {error_body}") from e
    except Exception as e:
        raise RuntimeError(f"Argon API Request failed: {e}") from e


def call_argon(
    prompt: str,
    context: Optional[str] = None,
    system_instruction: Optional[str] = None,
    max_output_tokens: int = 8192,
    temperature: float = 0.7,
) -> Dict[str, Any]:
    """Single-turn helper routing through call_argon_conversation."""
    combined_prompt = prompt
    if context:
        combined_prompt = f"### CONTEXT & CODE SNIPPETS:\n{context.strip()}\n\n### TASK / REASONING REQUEST:\n{prompt.strip()}"

    contents = [{"role": "user", "parts": [{"text": combined_prompt}]}]
    return call_argon_conversation(
        contents=contents,
        system_instruction=system_instruction,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Invoke Gemini 4 Argon for surgical reasoning tasks."
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        default="",
        help="Task prompt or reasoning question"
    )
    parser.add_argument(
        "--context-file",
        "-c",
        help="Path to file containing gathered code/context"
    )
    parser.add_argument(
        "--system",
        "-s",
        help="Custom system instruction"
    )
    parser.add_argument(
        "--max-tokens",
        "-m",
        type=int,
        default=8192,
        help="Maximum candidate output tokens (default: 8192)"
    )
    parser.add_argument(
        "--temperature",
        "-t",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output raw JSON response from Argon"
    )
    args = parser.parse_args()

    # Read context if provided
    context_text = ""
    if args.context_file:
        if args.context_file == "-":
            context_text = sys.stdin.read()
        elif os.path.exists(args.context_file):
            with open(args.context_file, "r", encoding="utf-8", errors="ignore") as f:
                context_text = f.read()
        else:
            sys.stderr.write(f"Warning: Context file {args.context_file} not found.\n")

    prompt = args.prompt.strip()
    if not prompt:
        if not sys.stdin.isatty() and not args.context_file:
            prompt = sys.stdin.read().strip()
        else:
            parser.error("Prompt argument is required (or pipe via stdin)")

    try:
        resp = call_argon(
            prompt=prompt,
            context=context_text,
            system_instruction=args.system,
            max_output_tokens=args.max_tokens,
            temperature=args.temperature,
        )

        usage = resp.get("usageMetadata", {})
        prompt_tokens = usage.get("promptTokenCount", 0)
        cand_tokens = usage.get("candidatesTokenCount", 0)
        total_tokens = usage.get("totalTokenCount", 0)
        sys.stderr.write(
            f"[Argon Usage] Prompt: {prompt_tokens} | Output: {cand_tokens} | Total: {total_tokens} tokens\n"
        )

        if args.json:
            print(json.dumps(resp, indent=2))
            return

        candidates = resp.get("candidates") or []
        if not candidates:
            sys.stderr.write("No candidate returned from Argon.\n")
            sys.exit(1)

        print(extract_model_text(candidates[0]))

    except Exception as e:
        sys.stderr.write(f"Error invoking Argon: {e}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
