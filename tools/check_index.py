#!/usr/bin/env python3
"""Validate galleries/index.json against the website loader contract.
Every vehicle must have a non-empty photos list of absolute https URLs,
and hero must be an absolute https URL equal to photos[0].
A relative hero (e.g. "01_exterior_hero.jpg") makes every VDP show 1/1."""
import json, sys
d = json.load(open('galleries/index.json'))
errs = []
for s, v in d.get('vehicles', {}).items():
    ph = v.get('photos') or []
    h = v.get('hero', '')
    if not ph: errs.append(f'{s}: empty photos')
    elif not all(isinstance(u, str) and u.startswith('https://') for u in ph): errs.append(f'{s}: non-absolute photo URL')
    if not str(h).startswith('https://'): errs.append(f'{s}: hero not absolute URL: {h!r}')
    elif ph and h != ph[0]: errs.append(f'{s}: hero != photos[0]')
if errs:
    print(f'index.json contract FAILED ({len(errs)}):'); print('\n'.join(errs[:50])); sys.exit(1)
print(f'index.json contract OK ({len(d.get("vehicles", {}))} vehicles)')
