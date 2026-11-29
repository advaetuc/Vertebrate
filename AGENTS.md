# Vertebrate agent guide

## Repository context

Read [CONTEXT.md](CONTEXT.md) for the authoritative architecture, conventions,
and agent guardrails. Read [HANDOFF.md](HANDOFF.md) for current status and open
items.

## Runtime boundaries

- The active application consists of the `app.py` entry point and the
  `app_modules/` package.
- Keep camera capture, model inference, tracking, and fall analysis in the
  camera worker. Keep widget updates on the GUI thread and Discord delivery on
  the dedicated sender thread.
- Keep the `frame_ready` analysis argument typed as `object` in the signal and
  receiving slot. Pass an image detached with `QImage.copy()` and a freshly
  built analysis dict across the thread boundary.
- Keep Ultralytics offline and load local weights only. Missing weights must
  fail locally without triggering a download.
- Never commit secrets, model weights, footage, or `runtime/`.

## Verification

Run the full suite from the repository root before finishing.

```bash
.venv/bin/python -m unittest discover -s tests -v
```
