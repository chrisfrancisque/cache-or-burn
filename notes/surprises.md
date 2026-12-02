# Surprises

Write each one down the moment it happens.

- 2026-12-02: The first `llama-bench` run spent ~30 s compiling Metal kernel libraries; the next run took ~0.16 s (cached).
- 2026-12-02: `uv` picked Python 3.14 even though we asked for 3.12, because `requires-python = ">=3.12"` allows the newest version.
