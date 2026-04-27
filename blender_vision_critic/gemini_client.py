"""Gemini/Nano Banana API boundary.

Tests should mock this module instead of calling Gemini.
"""

from __future__ import annotations

import os
import shlex
from pathlib import Path


def load_image_for_google(image_path: Path):
    try:
        from PIL import Image
    except ImportError as exc:
        raise SystemExit(
            "Pillow is required for API mode. Install with: python -m pip install pillow"
        ) from exc

    return Image.open(image_path)


def load_env_file_if_needed(env_path: Path) -> None:
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        if key not in {"GEMINI_API_KEY", "GOOGLE_API_KEY"}:
            continue
        try:
            parsed = shlex.split(value.strip(), comments=False, posix=True)
        except ValueError:
            parsed = [value.strip().strip("\"'")]
        if parsed:
            os.environ.setdefault(key, parsed[0])


def get_genai_client(env_file: Path):
    try:
        from google import genai
    except ImportError as exc:
        raise SystemExit(
            "google-genai is required for API mode. Install with: "
            "python -m pip install google-genai pillow"
        ) from exc

    load_env_file_if_needed(env_file)
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        raise SystemExit("Set GEMINI_API_KEY or GOOGLE_API_KEY before API mode.")
    return genai.Client()


def call_gemini_text(prompt: str, model: str, env_file: Path) -> str:
    """Text-only Gemini generation — no image input or output."""
    client = get_genai_client(env_file)
    response = client.models.generate_content(model=model, contents=[prompt])
    return "".join(part.text for part in response.parts if part.text)


def call_gemini_text_with_images(
    *,
    prompt: str,
    image_paths: list[Path],
    model: str,
    env_file: Path,
) -> str:
    """Multimodal Gemini call: text prompt + one or more images → text only."""
    client = get_genai_client(env_file)
    contents: list = [prompt] + [load_image_for_google(p) for p in image_paths]
    response = client.models.generate_content(model=model, contents=contents)
    return "".join(part.text for part in response.parts if part.text)


def save_first_response_image(response, output_path: Path) -> list[str]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    text_notes: list[str] = []
    image_saved = False
    for index, part in enumerate(response.parts):
        if part.text is not None:
            text_notes.append(part.text)
            continue
        if part.inline_data is not None:
            generated = part.as_image()
            suffix = output_path.suffix or ".png"
            if image_saved:
                numbered = output_path.with_name(
                    f"{output_path.stem}_{index:02d}{suffix}"
                )
                generated.save(numbered)
            else:
                generated.save(output_path)
                image_saved = True
    if not image_saved:
        raise RuntimeError(f"Gemini returned no image for {output_path.name}")
    return text_notes


def call_gemini_text_to_image(
    *,
    prompt: str,
    output_path: Path,
    model: str,
    env_file: Path,
) -> None:
    client = get_genai_client(env_file)
    response = client.models.generate_content(model=model, contents=[prompt])
    notes = save_first_response_image(response, output_path)
    if notes:
        output_path.with_suffix(".txt").write_text(
            "\n\n".join(notes) + "\n", encoding="utf-8"
        )

def call_gemini_image_edit_with_client(
    *,
    image_path: Path,
    prompt: str,
    output_path: Path,
    model: str,
    env_file: Path,
) -> None:
    client = get_genai_client(env_file)
    image = load_image_for_google(image_path)
    response = client.models.generate_content(model=model, contents=[prompt, image])
    notes = save_first_response_image(response, output_path)
    if notes:
        output_path.with_suffix(".txt").write_text(
            "\n\n".join(notes) + "\n", encoding="utf-8"
        )
