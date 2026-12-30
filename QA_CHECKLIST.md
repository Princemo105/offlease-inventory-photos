# OffLease Orlando Photo QA Checklist & Hard Publish Gate

## Hard Publish Gate — Vehicle-Mask Overlap Rule (Zero Tolerance)
**Rule (per Ezra Cohen, Dec 29, 2026):**
In any vehicle studio cover, hero (`heroes/<STOCK>.jpg`), or gallery composite (`galleries/<STOCK>/*.jpg`), **the background must never overlap any part of the vehicle silhouette — especially wheels, tires, or trim.**

- Any composite that fails the automated vehicle-mask overlap / wheel-visibility check (`tools/hero_guard.py`) is **blocked from going live** on `offleaseonly.com`, `offleaseonline.com`, and DealerCenter, and must be rebuilt from a real source frame showing the full vehicle and all wheels (never invent or fake a wheel).
- This gate is enforced automatically by:
  1. **GitHub Actions CI**: `.github/workflows/hero-guard.yml` (fails pushes and PRs on any wheel/overlap defect).
  2. **Local Git pre-push hook**: installed via `bash tools/install_hooks.sh`.

## Standing Vehicle Cover & Gallery Checklist
- [ ] **All wheels visible and intact**: No missing, erased, chopped, or background-covered tires or wheels.
- [ ] **Flat and level stance**: Vehicle sits flat and level on a horizontal ground plane — never tilted, high-angle, floating, or rear-lifted.
- [ ] **Closed body**: All doors, hood, trunk, and liftgate closed on covers.
- [ ] **Unclipped OffLease Orlando branding**: Purple OffLease Orlando logo clearly visible and unclipped at top center (never overlapped by the vehicle or website UI overlays).
- [ ] **Real photos only**: No AI-invented wheels or fake geometry. If no real full-wheel level source frame exists, place the vehicle on the lot reshoot list.
- [ ] **Carvana gallery layout order**:
  1. `01_exterior_hero.jpg` (matches `heroes/<STOCK>.jpg` 1-for-1)
  2. Exterior walk-around shots
  3. Interior shots (dash/steering wheel, front seats, console, rear seats, cargo)
  4. Detail / wheel / close-up shots
- [ ] **Disclosed stock photos**: Vehicles carrying the `STOCK PHOTO — ACTUAL VEHICLE PHOTOS COMING SOON` disclosure banner (e.g., `STK130698`, `059352T`, `STK8L615043`, `STK030530`) keep their disclosure banner and are skipped by the composite guard.
- [ ] **Dual-site & DealerCenter 1-for-1 parity**: `offleaseonly.com`, `offleaseonline.com`, and DealerCenter must carry the exact same QC-approved gallery.

- galleries/index.json: every `hero` must be the absolute https URL equal to `photos[0]` (enforced by tools/check_index.py in CI). A relative hero makes every vehicle page show only 1 photo (regression Dec 29, 2026).
