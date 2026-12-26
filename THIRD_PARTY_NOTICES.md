# Third-Party Notices & Provenance

## 1. `zyddnys/manga-image-translator`
- **Location:** `upstream/manga-image-translator/` (unmodified reference clone)
- **Repository:** `https://github.com/zyddnys/manga-image-translator`
- **Pinned commit:** `35bb0de1effe55e795188c072655808dad1b14c7` (`2026-12-23`)
- **License:** `GPL-3.0-only` (note: `pip-modules/mit-renderer` is `MIT`)
- **Checkpoints referenced in `configs/models.lock.json`:**
  - `detect-20241225.ckpt`, `comictextdetector.pt`, `comictextdetector.pt.onnx`, `ocr_ar_48px.ckpt`, `alphabet-all-v7.txt` (GitHub Releases `beta-0.3`)
  - `lama_large_512px.ckpt` (`dreMaz/AnimeMangaInpainting` on Hugging Face)
  - Note: verify upstream/checkpoint license terms individually prior to any public redistribution.

## 2. Vietnamese Localization Pack (`assets/vi_pack/`)
- **Source:** extracted from `kannan-translator` (`MIT` license)
- **Rules version:** `kannimy-vi-rules/v1.0` (§1–20; §21–22 stripped)
- **Knowledge Base:** `native_vi_phrasing.md` (30 `VI-*` rules)
- **Reference Python modules:** adapted cleanly without `ComicIR` or Kannan runtime dependencies.

## 3. Fonts (`assets/fonts/`)
- **Default font:** `Be Vietnam Pro` — **SIL Open Font License 1.1 (OFL-1.1)**
- Configurable and swappable through `assets/fonts/registry.json`.
- No proprietary Windows fonts (`arial.ttf`, `tahoma.ttf`, `comic.ttf`) are redistributed.
