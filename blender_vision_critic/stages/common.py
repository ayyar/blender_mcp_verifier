"""Shared prompt fragments for reference-generation stages."""


def base_constraints(subject: str) -> str:
    return f"""
Use the input image as the visual source of truth for the {subject}.
Preserve the object's proportions, silhouette, major surface breaks, and
camera-relative pose. Do not invent a different object. Use a plain white or
transparent-looking background unless this stage asks for a grid. Avoid text
except short modeling labels requested by the prompt.
    """.strip()
