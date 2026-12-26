"""Master Translation Prompt Loader and Versioning."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re


@dataclass(frozen=True)
class MasterPrompt:
    """Master translation policy prompt text, version, and cryptographic hash."""

    prompt_text: str
    prompt_version: str
    prompt_sha256: str
    path: Path

    def __iter__(self):
        """Allow tuple unpacking: prompt_text, prompt_version, prompt_sha256 = load_master_prompt()."""
        return iter((self.prompt_text, self.prompt_version, self.prompt_sha256))


CANDIDATE_PROMPT_PATHS = (
    Path("prompts/translation/master_v1.md"),
    Path("prompts/master_translation_prompt.md"),
    Path(__file__).parent / "master_prompt_v1.md",
)


def load_master_prompt(custom_path: str | Path | None = None) -> MasterPrompt:
    """
    Load the canonical master translation system prompt.

    Searches in order:
    1. custom_path (if provided)
    2. prompts/translation/master_v1.md (canonical Gate P3.1)
    3. prompts/master_translation_prompt.md
    4. src/kannan/translation/prompts/master_prompt_v1.md (packaged fallback)

    Returns:
        MasterPrompt instance containing prompt_text, prompt_version, prompt_sha256, path.
    """
    selected_path: Path | None = None

    if custom_path:
        p = Path(custom_path)
        if p.exists() and p.is_file():
            selected_path = p
        else:
            raise FileNotFoundError(f"Master translation prompt not found at explicit path: {custom_path}")
    else:
        for candidate in CANDIDATE_PROMPT_PATHS:
            if candidate.exists() and candidate.is_file():
                selected_path = candidate
                break

    if not selected_path:
        raise FileNotFoundError(
            "Canonical master translation prompt not found. Checked: "
            + ", ".join(str(p) for p in CANDIDATE_PROMPT_PATHS)
        )

    content_bytes = selected_path.read_bytes()
    prompt_text = content_bytes.decode("utf-8")
    prompt_sha256 = hashlib.sha256(content_bytes).hexdigest()

    # Extract version header e.g. "Version: kannan-translation-master/v1.0"
    version_match = re.search(r"^Version:\s*([^\r\n]+)", prompt_text, flags=re.MULTILINE)
    if version_match:
        prompt_version = version_match.group(1).strip()
    else:
        prompt_version = "kannan-translation-master/v1.0"

    return MasterPrompt(
        prompt_text=prompt_text,
        prompt_version=prompt_version,
        prompt_sha256=prompt_sha256,
        path=selected_path,
    )
