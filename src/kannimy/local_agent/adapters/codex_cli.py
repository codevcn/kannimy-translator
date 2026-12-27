"""Codex CLI thin preset adapter built on GenericCmdAdapter (TR-06)."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

from ..chunking import DialogueBoundaryChunker
from ..characters import PronounRelationshipRegistry
from ..glossary import GlossaryManager
from ..subprocess_runner import DEFAULT_MAX_OUTPUT_BYTES, DEFAULT_TIMEOUT_S, resolve_codex_argv
from ..vi_pack import ViPackBundle
from .antigravity_handoff import AntigravityHandoffAdapter
from .generic_cmd import GenericCmdAdapter

_FORBIDDEN_CODEX_FLAGS = frozenset({
    "--dangerously-bypass-approvals-and-sandbox",
    "--approve-for-me",
    "--dangerously-bypass-hook-trust",
})


def build_codex_exec_args(
    *,
    model: str | None = None,
) -> list[str]:
    """
    Build the fixed safe argument tail for `codex exec` (verified against codex-cli 0.180.0).

    Uses stdin `-`, read-only sandbox, ephemeral session, ignore-user-config (keeps CODEX_HOME auth),
    skip-git-repo-check, no color, and --output-last-message `{output_file}`.
    """
    args = [
        "exec",
        "--sandbox",
        "read-only",
        "--ephemeral",
        "--skip-git-repo-check",
        "--ignore-user-config",
        "--color",
        "never",
        "--output-last-message",
        "{output_file}",
    ]
    if model is not None and str(model).strip():
        clean_model = str(model).strip()
        if clean_model.startswith("-") or "\x00" in clean_model:
            raise ValueError(f"Invalid --model value: {model!r}")
        args.extend(["--model", clean_model])
    args.append("-")
    assert not (_FORBIDDEN_CODEX_FLAGS & set(args))
    return args


class CodexCliAdapter(GenericCmdAdapter):
    """Thin Codex CLI preset subclassing GenericCmdAdapter."""

    def __init__(
        self,
        *,
        model: str | None = None,
        codex_exe: str | Path | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = 1,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        pass_env: Sequence[str] = (),
        base_env: Mapping[str, str] | None = None,
        vi_pack: ViPackBundle | None = None,
        chunker: DialogueBoundaryChunker | None = None,
        pronoun_registry: PronounRelationshipRegistry | None = None,
        glossary_manager: GlossaryManager | None = None,
        handoff_adapter: AntigravityHandoffAdapter | None = None,
    ) -> None:
        self._model = model.strip() if isinstance(model, str) and model.strip() else None
        self._codex_exe = Path(codex_exe) if codex_exe is not None else None
        tail = build_codex_exec_args(model=self._model)
        super().__init__(
            argv_template=["codex", *tail],
            input_mode="stdin",
            output_mode="file",
            timeout_s=timeout_s,
            max_retries=max_retries,
            max_output_bytes=max_output_bytes,
            pass_env=pass_env,
            base_env=base_env,
            vi_pack=vi_pack,
            chunker=chunker,
            pronoun_registry=pronoun_registry,
            glossary_manager=glossary_manager,
            handoff_adapter=handoff_adapter,
            adapter_name="codex_cli",
        )

    def _resolve_command_template(self, env: Mapping[str, str]) -> list[str]:
        prefix = resolve_codex_argv(explicit_exe=self._codex_exe, env=env)
        tail = build_codex_exec_args(model=self._model)
        return [*prefix, *tail]
