# Kaggle / ML Competition Playbook

<!-- Default branch: main -->

Portable scaffold + skill for Kaggle-style ML competitions. Clone once,
point Claude Code at it at the start of every new competition to get:

- the `/kaggle-kickoff` skill that walks Day 1 setup,
- a `template/` folder tree you drop into a fresh competition repo,
- a portable `CLAUDE.md` playbook (methodology, workflow norms).

Derived from "The Perfect Fit" competition (Apr 2026).

## Layout

```
CLAUDE.md                               Portable playbook — methodology + workflow norms.
template/                               Folder tree to drop into a new competition repo.
  CLAUDE.md                             Competition-specific CLAUDE.md stub (session log, hypothesis board).
  README.md                             Competition README stub.
  LEARNINGS.md                          Portable-pattern capture stub.
  REPORT.md                             Work-report stub.
  brief.md                              Host-material paste target.
  requirements.txt                      Common ML stack, with optional deps commented out.
  .gitignore                            Ignores data/, unpinned submissions, caches.
  src/                                  Portable helpers: data splits, CV, EDA, tuning, distribution-shift.
  tests/                                Pytest suite covering src/.
  {data,submissions,notebooks,scripts,plots,legacy}/.gitkeep
.claude/skills/kaggle-kickoff/SKILL.md  /kaggle-kickoff — Day 1 walk-through.
```

## Bootstrap a new competition repo

```bash
# 1. Create (or `cd` into) an empty competition repo, e.g.
mkdir my-next-kaggle && cd my-next-kaggle && git init

# 2. Fetch this scaffold into a scratch dir
git clone -b claude/kaggle-playbook \
  https://github.com/chris0leite-ui/kaggle-claude-code-setup.git \
  /tmp/kaggle-playbook

# 3. Copy the folder tree and the kickoff skill into the new repo
cp -r /tmp/kaggle-playbook/template/. .
mkdir -p .claude/skills
cp -r /tmp/kaggle-playbook/.claude/skills/kaggle-kickoff .claude/skills/

# 4. First commit
git add .
git commit -m "Bootstrap competition scaffold"
```

Then open Claude Code in the new repo and invoke `/kaggle-kickoff`.
The skill walks folder-structure bootstrap (skipped if already done),
`brief.md` collection, LB budget, rank, deadline, credential check,
and daily-log initialisation.

## What goes where in a competition repo

| File / dir | Purpose |
|---|---|
| `brief.md` | Verbatim host material (description, rules, eval, data). |
| `CLAUDE.md` | Running development log, session log, hypothesis board. |
| `LEARNINGS.md` | Portable patterns to promote back into this playbook. |
| `REPORT.md` | Work report: observations, models, results, rejected ideas. |
| `README.md` | TL;DR, reproduction instructions, leaderboard tiers. |
| `data/` | Kaggle-downloaded CSVs. Gitignored. |
| `submissions/` | Built submission CSVs. Only `submission_*.csv` committed. |
| `notebooks/` | Final narrative notebooks. |
| `scripts/` | Reproducible analysis and submission-builder scripts. |
| `plots/` | High-signal diagnostics, organised by topic. |
| `legacy/` | Archive of exploratory code, stale plots, dead ends. |
| `src/` | Portable helpers (CV, holdout split, EDA, tuning, distribution-shift KS). |
| `tests/` | Pytest suite for `src/`. Move to `legacy/` once the pipeline stabilises. |

## Maintaining the scaffold

Treat the `claude/kaggle-playbook` branch as the canonical playbook.
When a competition surfaces a new transferable lesson:

1. Capture it in the competition repo's `LEARNINGS.md` first.
2. Once it survives a second competition, promote it into this repo's
   `CLAUDE.md` (methodology) or `template/` (scaffold).
3. Existing competition repos can `cherry-pick` or manually merge.
