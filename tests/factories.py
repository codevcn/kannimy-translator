"""Shared synthetic Kannimy series/chapter builders for tests (SSOT for schema 1.0 fixtures)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from PIL import Image

from kannimy.workspace import compute_sha256


@dataclass(frozen=True)
class SyntheticSeries:
    series_dir: Path
    chapter_id: str
    chapter_dir: Path
    image_paths: list[Path]
    source_hashes: dict[str, str]
    chapter_snapshot: dict[str, str]


def _write_chapter(
    series_dir: Path,
    *,
    chapter_id: str,
    chapter_number: str,
    language: str,
    pages: int,
    image_size: tuple[int, int],
    image_color: tuple[int, int, int],
    filenames: Sequence[str] | None,
    draw_fn: Callable[[Image.Image], None] | None,
) -> tuple[Path, list[Path], dict[str, str], dict[str, str]]:
    ch_dir = series_dir / "chapters" / chapter_id
    ch_dir.mkdir(parents=True, exist_ok=True)
    names = list(filenames) if filenames is not None else [f"{i + 1:03d}.png" for i in range(pages)]
    w, h = image_size

    paths: list[Path] = []
    hashes: dict[str, str] = {}
    assets: list[dict[str, object]] = []
    for idx, fname in enumerate(names):
        img_path = ch_dir / fname
        img = Image.new("RGB", (w, h), color=image_color)
        if draw_fn is not None:
            draw_fn(img)
        img.save(img_path, format="PNG")
        sha = compute_sha256(img_path)
        paths.append(img_path)
        hashes[fname] = sha
        assets.append(
            {
                "index": idx,
                "filename": fname,
                "width": w,
                "height": h,
                "size_bytes": img_path.stat().st_size,
                "sha256": sha,
            }
        )

    ch_path = ch_dir / "chapter.json"
    ch_path.write_text(
        json.dumps(
            {
                "schema_version": "kannimy-chapter/1.0",
                "chapter_number": chapter_number,
                "language": language,
                "page_count": len(assets),
                "assets": assets,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    snapshot = {**hashes, "chapter.json": compute_sha256(ch_path)}
    return ch_dir, paths, hashes, snapshot


def make_series(
    root: Path,
    *,
    folder_name: str | None = None,
    slug: str = "demo-series",
    title: str = "Demo Series",
    chapter_id: str = "chapter_1",
    chapter_number: str = "1",
    language: str = "en",
    reading_direction: str = "rtl",
    target_language: str = "vi",
    tags: Sequence[str] | None = None,
    provider: str | None = None,
    provider_series_id: str | None = None,
    lore_text: str | None = "",
    pages: int = 1,
    filenames: Sequence[str] | None = None,
    image_size: tuple[int, int] = (240, 320),
    image_color: tuple[int, int, int] = (255, 255, 255),
    draw_fn: Callable[[Image.Image], None] | None = None,
) -> SyntheticSeries:
    """Create a valid kannimy-series/1.0 folder with one chapter and SHA-256 hashes."""
    sdir = root / (folder_name if folder_name is not None else slug)
    sdir.mkdir(parents=True, exist_ok=True)

    series_meta: dict[str, object] = {
        "schema_version": "kannimy-series/1.0",
        "title": title,
        "slug": slug,
        "reading_direction": reading_direction,
        "target_language": target_language,
    }
    if tags is not None:
        series_meta["tags"] = list(tags)
    if provider is not None:
        series_meta["provider"] = provider
    if provider_series_id is not None:
        series_meta["provider_series_id"] = provider_series_id

    (sdir / "series.json").write_text(json.dumps(series_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if lore_text is not None:
        (sdir / "lore.txt").write_text(lore_text, encoding="utf-8")

    ch_dir, paths, hashes, snapshot = _write_chapter(
        sdir,
        chapter_id=chapter_id,
        chapter_number=chapter_number,
        language=language,
        pages=pages,
        image_size=image_size,
        image_color=image_color,
        filenames=filenames,
        draw_fn=draw_fn,
    )
    return SyntheticSeries(
        series_dir=sdir,
        chapter_id=chapter_id,
        chapter_dir=ch_dir,
        image_paths=paths,
        source_hashes=hashes,
        chapter_snapshot=snapshot,
    )


def make_multi_chapter_series(
    root: Path,
    chapters: Sequence[tuple[str, str]],
    *,
    slug: str = "mc-series",
    title: str = "Multi-Chapter Test",
    language: str = "en",
    reading_direction: str = "rtl",
    target_language: str = "vi",
    tags: Sequence[str] | None = ("Action", "Girls' Love"),
    provider: str = "mangadex",
    provider_series_id: str | None = "series-uuid-1",
    lore_text: str = "Original user lore line.",
    image_size: tuple[int, int] = (240, 320),
) -> Path:
    """Create a valid kannimy-series/1.0 folder containing multiple 1-page chapters."""
    sdir = root / slug
    sdir.mkdir(parents=True, exist_ok=True)
    series_meta: dict[str, object] = {
        "schema_version": "kannimy-series/1.0",
        "title": title,
        "slug": slug,
        "reading_direction": reading_direction,
        "target_language": target_language,
        "provider": provider,
    }
    if tags is not None:
        series_meta["tags"] = list(tags)
    if provider_series_id is not None:
        series_meta["provider_series_id"] = provider_series_id

    (sdir / "series.json").write_text(json.dumps(series_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (sdir / "lore.txt").write_text(lore_text, encoding="utf-8")

    for ch_id, ch_num in chapters:
        _write_chapter(
            sdir,
            chapter_id=ch_id,
            chapter_number=ch_num,
            language=language,
            pages=1,
            image_size=image_size,
            image_color=(255, 255, 255),
            filenames=None,
            draw_fn=None,
        )
    return sdir
