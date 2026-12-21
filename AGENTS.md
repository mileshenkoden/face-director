# face-director — Project Rules

- Commercial-clean license invariant: MIT / Apache-2.0 / BSD / ISC / CC0 ONLY (zero FLAME, SMPL-X, InsightFace, Inria NC, GPL/AGPL).
- Read `docs/HANDOFF.md`, `CLAUDE.md`, and `docs/TASKS.md` first for current wave state, locked decisions, and next-step playbook.
- Execution delegation: follow the local `agy-claude-workers` skill (1:8 Gemini:Claude split inside Antigravity; external Claude Code CLI paused).
- Keep `core/` behavior/interpolation logic pure and unit-tested (`uv run pytest -q`); keep `client/` sync math pure and unit-tested (`npm test` + `npm run build`).
- Never run `git commit`, `git push`, or add unapproved dependencies without user permission.
