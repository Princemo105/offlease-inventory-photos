# OffLease Orlando Inventory Photos (`offlease-inventory-photos`)

Branded white-studio hero images (`heroes/<STOCK>.jpg`) and full vehicle galleries (`galleries/<STOCK>/`, indexed by `galleries/index.json`) for `offleaseonly.com` and `offleaseonline.com`.

Stock-photo fallbacks carry the **"STOCK PHOTO — ACTUAL VEHICLE PHOTOS COMING SOON"** disclosure banner and must not be stripped.

## Automated Composite & Wheel-Overlap Publish Gate

Every studio cover and gallery composite is gated by `tools/hero_guard.py`. See [`QA_CHECKLIST.md`](QA_CHECKLIST.md) for the full standing rules.

### Run locally (full `rembg` segmentation)
```bash
/workspace/photo-standard/.venv/bin/python tools/hero_guard.py heroes/ galleries/ \
  --mode rembg --studio-only --fail-on-flag --fail-on-wheel-only
```

### Run in lightweight CI mode (OpenCV, no model weights)
```bash
python3 tools/hero_guard.py heroes/<STOCK>.jpg --mode fast --studio-only --fail-on-flag --fail-on-wheel-only
```

### Install the local Git pre-push hook
```bash
bash tools/install_hooks.sh
```

GitHub Actions (`.github/workflows/hero-guard.yml`) automatically checks changed images in `heroes/**` and `galleries/**/*.jpg` on every push and pull request and blocks merges if any studio composite fails the wheel/mask-overlap check.
