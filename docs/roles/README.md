# Roles

Speed Heads is run as a small team of agent roles. Each role owns specific outputs in this repo, so its work can be reviewed like anyone else's.

| Role | Owns | Outputs |
|---|---|---|
| Tech Lead | Plan, milestones, scope, trade-offs | `PLAN.md`, `docs/adr/` |
| Research Engineer | EAGLE-3 / 3.1 papers and code, the training recipe, framework choice | `docs/research/`, `recipes/`, ADR-002 |
| ML Engineer | Prompt mix, response regeneration, training runs | `configs/data/`, `scripts/data/`, `scripts/train/`, `docs/data/` |
| Performance Engineer | vLLM integration, serving flags, benchmark harness | `src/speed_heads/bench/`, `scripts/bench/`, `configs/bench/` |
| Eval Engineer | Greedy equality, benchmark fairness, sign-off on every results table | `src/speed_heads/eval/`, ADR-003, `docs/review/eval-signoff-*.md` |
| Code Reviewer | Reviews every PR here and any upstream PR before Veer sees it | `docs/review/` |
| Writer | README, Hugging Face model card, blog post with charts | `README.md`, `docs/model-card.md`, `docs/blog/` |

## Rules for every role

- Small PRs with tests. CI (lint plus unit tests on CPU) must pass before merge.
- Every run logs seed, config, config hash, git sha, package versions and hardware (`speed_heads.runlog`).
- Results tables come from logs via `sh-make-tables`. Never type a number into a table.
- Respect model licenses and dataset terms. Record each source in `docs/licenses.md`.
- No GPU rental or spend without Veer's yes. Nothing goes public until Veer says publish.
- Upstream PRs follow the project's contributing guide and are shown to Veer before they are opened.
