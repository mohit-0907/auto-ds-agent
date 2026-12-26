# auto-ds-agent

An agent that ingests a tabular dataset, infers the ML task, writes and self-repairs
feature engineering code in a sandbox, benchmarks candidate models, and recommends the
best pipeline with a written justification.

**Core principle: the LLM makes judgments, Python does the computation.** Every metric,
statistic, and training run is deterministic. The LLM is confined to three nodes —
task routing, feature-engineering codegen, and the final report.

Status: **complete (v1)**: a CLI and a web app (FastAPI + React, live progress over
Server-Sent Events) take a CSV to a number-verified report, a leaderboard and a saved
model; a Docker image runs it all. CI runs the test suites and builds the image on every
push. `PROJECT_PLAN.md` has the full phase breakdown.

**Live demo (read-only): https://mohit-0907.github.io/auto-ds-agent/**: four finished runs
with every step, the report and the generated code. It is a static site, so it cannot start
runs; see [Public demo](#public-demo-read-only).

![A Titanic run in the web app: attempt 1 fails the sandbox's row-count check, the LLM repairs it on attempt 2, and Hist Gradient Boosting is recommended](docs/demo.gif)

*A real run on the Titanic sample, recorded in [demo mode](#web-app): the first failure is
staged. The script appends a wrapper that drops one row to attempt 1 (its code is shown in
the clip), the sandbox rejects it, and attempt 2 is the LLM's own repair after reading that
error. Waiting stretches play at 8× speed.*

## Quick start

With Docker only (nothing else to install):

```bash
git clone <this repository> && cd auto-ds-agent
cp .env.example .env                  # then set OPENAI_API_KEY=sk-... (no quotes)
docker build -t autods .
docker run --rm -p 127.0.0.1:8000:8000 --env-file .env -v autods-runs:/app/runs autods
```

Open http://127.0.0.1:8000, pick a sample dataset, say what to predict, and watch the run.
A run takes about a minute and costs about $0.02 in LLM calls. Without Docker, see
[Web app](#web-app) (uv and Node.js) or [Usage](#usage) (command line only).

## Architecture

![Agent graph](docs/graph.png)

Dashed arrows are decisions made in code by reading the shared state:

- **sanity_check → end** when there is no supported task (profiling failed, or the task is
  out of scope, e.g. time-series forecasting).
- **fe_codegen → sandbox → fe_codegen** is the corrective loop: the LLM writes feature
  engineering code, a sandboxed subprocess runs and validates it, and on failure the error
  goes back to the LLM. At most 3 attempts, enforced by the graph, not the prompt.
- **→ fallback_fe** after 3 failures, or if the LLM cannot be reached: a deterministic
  pandas recipe, so the run degrades instead of failing.
- **→ arena** once features exist: six models (a dummy baseline, a linear model, random
  forest, HistGradientBoosting, XGBoost, LightGBM) are cross-validated on the same five
  folds. The best mean wins only if it beats every simpler model on at least 4 of 5 folds;
  otherwise the simpler model wins. Given the same features, the leaderboard is identical
  on every run. (The generated feature code itself can vary between runs: current LLMs do
  not accept temperature 0.)

The diagram is generated from the code (`uv run python scripts/render_graph.py`); a test
fails if `docs/graph.mmd` no longer matches the graph.

## Why the LLM only judges

An LLM is good at reading a description and a data profile and making a call: *which*
column is the target, *what* features make sense for this table, *how* to explain a
result. It is bad at being the source of a number: it produces plausible figures that
nobody can check, and different ones on every run. So the work is split:

| The LLM decides (3 nodes) | Python computes and checks |
|---|---|
| **Router:** the task type and target column | **Sanity check:** the target's real statistics can overrule it (e.g. "binary" on 600 distinct floats becomes regression) |
| **Feature codegen:** pandas code for this dataset | **Sandbox + validator:** the code runs in a subprocess and is accepted only if the row count, target, column types and leakage checks pass |
| **Reporter:** five prose sections | **Facts sheet + number check:** every metric, lift and table is computed in Python; every number in the prose must match a fact (rounding allowed), or the reporter gets one retry naming the wrong numbers, then the report carries a visible warning |

Every LLM answer arrives as a typed Pydantic object (structured output), never parsed out
of free text. What this buys, measured:

- **Reproducible results.** Given the same features, the leaderboard is identical on
  every run, on Windows and in the Linux container alike (Titanic: HistGradientBoosting,
  ROC-AUC 0.884, both).
- **No invented numbers.** A metric in the report either matches the arena's own
  calculation or is flagged.
- **Cheap and bounded.** Usually three calls per run; more only when a feature attempt
  fails (at most 3 attempts, enforced by the graph) or the report's number check asks for
  its one retry. $0.023 per full run on average.
- **It degrades instead of failing.** If the feature-code LLM fails, a fixed pandas recipe
  makes the features; if the reporter fails, the report keeps its tables with a note; if
  the router fails, the run ends with a report saying why. None of these crash the run.

## Evaluation

Live runs against the real LLMs (`uv run pytest tests/eval_<name>.py -s`). They are not part
of the test suite or CI, since they cost money and need the network. Each eval writes its
numbers to a JSON file in `runs/`. The scoring functions are unit-tested offline, against
the real error messages of the contract, executor and router.

### Does the LLM's feature code help?

**On accuracy: not measurably. It ties with a fixed recipe.** `tests/eval_ablation.py`
takes the feature tables the LLM wrote in the feature eval below (12 OpenML datasets,
3 runs each). It compares each one with the table the agent's fallback recipe makes for the
same data. That recipe is plain pandas: impute medians, drop ID columns, one-hot encode
text. Both tables go through the same arena: the same seeded folds (checked by hashing the
target), the same six models, the same selection rule. A run counts as a win or a loss only
when one side clearly beats the other by the arena's own rule: a better mean, and better
on at least 4 of the 5 folds. Anything else is a tie. The comparison reuses the saved
features, so it makes no LLM calls.

The table compares the model the arena chose on each side. Columns that are only known
after the outcome are removed from both tables (see "fair vs raw" below). ↑ = higher is
better, ↓ = lower is better.

| Dataset | Metric | Fallback recipe | LLM features (run 1 · 2 · 3) | LLM runs W–T–L | Verdict |
|---|---|---|---|---|---|
| anneal | macro F1 ↑ | 0.966 | 0.972 · 0.973 · 0.970 | 0–3–0 | tie |
| colic | ROC-AUC ↑ | 0.802 | 0.800 · 0.800 · 0.800 | 0–0–3 | loss |
| credit_approval | ROC-AUC ↑ | 0.935 | 0.935 · 0.935 · 0.935 | 0–3–0 | tie |
| dresses_sales | ROC-AUC ↑ | 0.579 | 0.596 · 0.596 · 0.596 | 3–0–0 | win |
| eucalyptus | macro F1 ↑ | 0.634 | 0.666 · 0.666 | 2–0–0 | win |
| house_sales | RMSE ↓ | 120,631 | 121,200 · 121,200 · 119,723 | 1–2–0 | tie |
| kick | ROC-AUC ↑ | 0.782 | 0.780 · 0.780 · 0.780 | 0–0–3 | loss |
| mercedes | RMSE ↓ | 8.436 | 8.452 · 8.452 · 8.452 | 0–3–0 | tie |
| moneyball | RMSE ↓ | 23.98 | 23.90 · 23.90 · 23.90 | 3–0–0 | win |
| soybean | macro F1 ↑ | 0.958 | 0.958 · 0.958 · 0.958 | 0–3–0 | tie |
| speed_dating | ROC-AUC ↑ | 0.8732 | 0.8734 · 0.8748 · 0.8745 | 0–3–0 | tie |
| us_crime | RMSE ↓ | 0.1333 | 0.1395 · 0.1395 · 0.1354 | 0–0–3 | loss |

- **Per dataset: 3 wins, 6 ties, 3 losses.** Per run: 9 wins, 17 ties and 9 losses out of
  35 (eucalyptus has 2 runs; the third was lost to a connection error).
- **Mean difference:** +0.005 for classification (half a point of ROC-AUC or F1). For
  regression the RMSE is 0.9% *worse*.
- **Same model on both sides** (HistGradientBoosting against HistGradientBoosting, so the
  arena's choice of model cannot hide or create a difference): 3 wins, 24 ties, 8 losses.
- **Fair vs raw.** Two datasets contain columns that are only known after the outcome. In
  colic (predict whether the lesion was surgical), `surgery` and `outcome` are known
  afterwards. In moneyball (predict runs scored), `W`, `Playoffs`, `RankSeason` and
  `RankPlayoffs` are known afterwards. I listed these columns by hand, and "fair" removes them
  from both tables. The recipe treats each column on its own, so removing them afterwards
  is the same as removing them first. Raw, with nothing removed, gives the same verdict
  counts, but the mean classification difference becomes −0.006. The reason is colic: the
  recipe keeps the post-outcome columns and scores 0.891, while the LLM left them out in all
  3 runs and scored 0.800.

How to read it:

- **On clean tabular data, the LLM mostly writes what the recipe already does**: impute,
  encode, drop IDs. Tree models need little feature engineering, so there is not much to
  gain. On credit_approval and soybean the two tables score exactly the same.
- **The wins are small**: +0.017 ROC-AUC on dresses_sales, +0.03 macro F1 on eucalyptus,
  and 0.3% lower RMSE on moneyball.
- **The losses come from the LLM's own choices, and one was checked.** On us_crime the LLM
  replaced the state code with a frequency count, and dropped `county`, `community` and
  `fold`. Removing those four columns from the recipe's table reproduces the loss
  (HistGradientBoosting RMSE 0.1333 → 0.1371; the LLM's table gives 0.1367). So the loss
  comes from that decision, not from noise. On colic and kick the losses are about 0.002,
  but the recipe wins on 4 of 5 folds every time.
- **The LLM's measurable value is judgment about leaks, not accuracy, and that judgment is
  not consistent.** On colic it left out the post-outcome columns in 3 of 3 runs; the recipe
  cannot know they are post-outcome. It also caught most of the planted leaks (next
  section). On moneyball, however, it kept the season's wins `W` in all 3 clean runs.
- **XGBoost and LightGBM crashed on some feature names, on both sides.** On colic, XGBoost
  failed in every arena (feature names containing `[` or `<`). On speed_dating, XGBoost and
  LightGBM both failed (special JSON characters). The arena records the failed model and
  carries on with the other five, so both sides are affected equally. This is a known bug
  (see Known limitations).

### Generated feature code

`tests/eval_fe_v2.py` uses 12 OpenML datasets, pinned by ID and version
(`scripts/fetch_openml.py`) and chosen because they are messy: 63% missing values (anneal),
19 classes (soybean), 73k rows (kick), 127 columns (us_crime), 377 columns (mercedes). The
target is given and each dataset runs 3 times. Four of the datasets are also run with a
planted leak: an exact re-coding of the target (`ref_code`) or a noisy proxy that
correlates 0.9 with it (`assessment_score`).

| What | Result |
|---|---|
| Passes the contract on the first attempt (clean runs) | **35/35** (1 of 36 runs lost to an OpenAI connection error in the router) |
| First attempt, all runs including leak variants | **58/59** |
| Passes within 3 attempts | **59/59** |
| Planted exact leak kept out of the features | **9/12** |
| Planted noisy leak kept out of the features | **12/12** |
| LLM cost | $1.22 in total, **$0.020 per run** |

- The one failure (a pyarrow `TypeError` on moneyball) was repaired by the LLM on attempt 2.
- **All 3 missed exact leaks are eucalyptus.** The LLM took `ref_code` for an ID code and
  one-hot encoded it. Each resulting column correlates only 0.79 with the target, and the
  contract checks one column at a time (threshold 0.99), so it cannot see a leak that has
  been spread over dummy columns.

### Router

`tests/eval_router.py` has 48 cases in 9 categories: explicit descriptions (the v1 set),
vague descriptions, unnamed targets, coded column names (`c1…c10`, Spanish), two plausible
targets, out-of-scope requests, in-scope requests that sound out of scope, adversarial
cases (typos, a Spanish description), and wide tables. Every case runs 3 times on both
models.

| What | gpt-6-luna (in use) | gpt-6.1-sol |
|---|---|---|
| Cases right in all 3 runs | **48/48** | **48/48** |
| Out-of-scope requests | 21 right refusals, 0 wrong refusals, 0 impossible requests accepted | same |
| Cost per call | **$0.0003** | $0.0055 (~18×) |

- **The eval found a real bug.** The profile shows 40 columns in detail. Before the fix, a
  target outside those 40 could not be chosen, and the wide-table cases scored **0/4 on both
  models**. On a 300-column table, both models silently picked the last visible column as
  the target, with confidence 0.65–0.84. That run would have trained and reported a model of
  the wrong target. The profile now lists every column by name: **4/4 on both models**.
- **This is still a ceiling, not a rate.** The harder cases test language understanding,
  which frontier models have. With no mistakes there is nothing to measure calibration on,
  and the sanity check never had to change a decision.

### Full pipeline (v1 evals)

| What | How | Result |
|---|---|---|
| Chosen model clearly beats the dummy baseline | 5 datasets, full pipeline (`eval_arena`) | **5/5** |
| Same features → identical leaderboard | the same 5, arena re-run on the saved features | **5/5** |
| Repair loop under injected faults | `eval_graph` | a dropped row was repaired on attempt 2; a 0.01 s timeout failed all 3 attempts and the fallback took over |
| LLM cost per full run | `token_cost_usd` of 14 real CLI and web runs | **$0.023** mean ($0.019–$0.027) |

Other caveats:

- **A good score is not always a good model.** On `healthexp` (life expectancy by country and
  year), the arena reports an RMSE of 0.32 years. Random K-fold lets a model fill in a gap
  between a country's neighbouring years, so forecasting future years would be far less
  accurate. The report flagged this as a caveat; the agent cannot detect it.
- **There is no retry on transient LLM errors.** 2 of about 62 live runs hit an OpenAI
  connection error. In the router, the run ends without a model. In feature code
  generation, the agent goes straight to the fallback recipe.
- **All datasets are public**, so the LLM may know them.

## Usage

```bash
uv sync
cp .env.example .env          # then set OPENAI_API_KEY
uv run autods run datasets/Titanic-Dataset.csv --description "Predict who survived"
```

**Example output:** [`docs/example_run/report.md`](docs/example_run/report.md), produced by
one command on a dataset the agent had never seen (car fuel efficiency, no target given),
with the generated [`fe_code.py`](docs/example_run/fe_code.py) and
[`leaderboard.csv`](docs/example_run/leaderboard.csv).

Each run gets its own folder under `runs/` with `report.md`, `leaderboard.csv`,
`best_pipeline.joblib`, `fe_code.py` and `run.json`. `--target` names the column to predict
(otherwise it is inferred); `--verbose` shows detailed logs. Exit codes: `0` a model was
recommended, `2` bad command line or the API key is not set, `3` the run ended without a
model (the report says why).

## Web app

The same agent with a browser interface: upload a table, watch every stage live
(including the feature-code retries), then read the leaderboard and report and download
the artifacts.

```bash
uv sync
cp .env.example .env                       # then set OPENAI_API_KEY
cd web && npm install && npm run build && cd ..   # once; needs Node.js 22.12+
uv run autods serve                        # then open http://127.0.0.1:8000
```

1. **New run:** drop a CSV or Parquet file (or pick a sample dataset), say in words what
   to predict, and optionally name the target column. Click **Start run**.
2. **Steps:** each stage appears as it finishes. Click a step to see what it produced:
   the router's decision, the generated feature code, a sandbox error and the retry.
3. **Results:** the recommended model, how far it beats the baseline, the fold-by-fold
   evidence for choosing it, the full leaderboard, and the files to download.
4. **Report** and **Feature code** tabs hold the written report and the code the model's
   features came from. **All runs** lists every past run, from the web app or the CLI.

One run at a time: a second upload while a run is in progress is refused. For frontend
development, run `npm run dev` in `web/` instead of building; it proxies `/api` to
`autods serve` on port 8000.

**Demo mode.** Generated feature code usually passes on the first attempt, so an ordinary
run rarely shows the repair loop. `uv run python scripts/demo_serve.py` starts the same app
but breaks attempt 1 of every run on purpose: it appends a wrapper that drops one row, the
sandbox rejects the result ("Row count changed"), and the LLM reads that error and writes
attempt 2 itself. The injected code is visible in attempt 1's step, so a recording made
this way shows openly that the first failure was staged.

## Docker

Only Docker is needed: no Python, uv or Node.js on the host.

```bash
docker build -t autods .
docker run --rm -p 127.0.0.1:8000:8000 --env-file .env -v autods-runs:/app/runs autods
# then open http://127.0.0.1:8000
```

- **`--env-file .env`** passes the API key when the container starts; the image never
  contains it (`.dockerignore` keeps `.env` out of the build). Docker reads the file
  literally, so write `OPENAI_API_KEY=sk-...` without quotes. Or pass it from the shell:
  `-e OPENAI_API_KEY`. Forget it, and the app still opens but refuses to start a run,
  saying which key is missing.
- **`-p 127.0.0.1:8000:8000`** publishes the app on this machine only. The app has no
  login, and plain `-p 8000:8000` would let anyone on the network start runs on your key.
  The container's log says `http://0.0.0.0:8000`: that is the address inside the
  container, not one to open.
- **`-v autods-runs:/app/runs`** keeps the run history in a named volume, so it survives
  the container being removed. Without it, every run is lost with the container. A new
  volume starts with the four example runs from `showcase/runs/` (see below).

The image (about 1.3 GB, mostly scikit-learn, XGBoost, LightGBM and pandas) is built in
two stages: Node builds the frontend, and only the built files are copied into a slim
Python image, which runs as an ordinary user that can write to `runs/` and nowhere else.
CI builds it and checks that it starts on every push.

## Public demo (read-only)

The public demo is a static website on GitHub Pages: no server, no API key. Visitors can
open four finished runs and go through every tab: Results, Report, Steps and Feature code.
Uploads are switched off, and the page shows a notice instead of the form.

Why read-only: a public server running the agent would need an API key, and code inside
the sandbox can read the server's environment (see Known limitations). Every visitor's run
would also cost money. Finished runs never change, so they need no server at all.

- **The example runs** are in `showcase/runs/`, made by `scripts/bake_showcase.py` (real
  LLM calls, ~$0.10). It runs the four runs through the web app's own `RunManager`, then
  copies them without local paths, trace links or `best_pipeline.joblib`: a public page
  should not hand out pickles. The Titanic run's first feature attempt is broken on
  purpose, the same staged fault as the demo GIF, so the demo shows a real repair. The
  Dockerfile also copies these runs into every image.
- **The static site** is the same React app built with `VITE_STATIC=1`
  (`npm run build:static`). It reads `data/*.json` instead of calling `/api/...`, shows a
  finished run's saved events instead of opening a live stream, and uses `#/runs/<id>`
  addresses, because GitHub Pages has no server to answer a reload of `/runs/<id>`.
  `scripts/export_static.py` writes `data/`: it asks the real API in-process (FastAPI's
  `TestClient`, read-only, over `showcase/runs/`), so every file is exactly what the server
  would send.
- **Deploying** is `.github/workflows/pages.yml`, on every push to `main`: build, export,
  publish. One-time setup: Settings → Pages → Source: "GitHub Actions".
- **Read-only server mode** (`AUTODS_READ_ONLY=1`) does the same for a running server:
  past runs are shown, `POST /api/runs` answers 403, and no key is needed. It is for
  hosting the Docker image somewhere public; the static site does not use it.

## Monitoring

Runs can be traced in [LangSmith](https://smith.langchain.com). Tracing is off by default;
to turn it on, add to `.env` (Docker: the same file via `--env-file`):

```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
```

Each run is then one trace: a span per graph node (profiler, router, every feature attempt
and its sandbox run, the arena, the reporter) with its duration, and inside the LLM nodes
the prompt, the structured answer and the token counts. Runs are tagged `cli`, `api` or
`eval` and carry the run folder and dataset name as metadata. `run.json` records the trace
ID, and the web app's Results tab links to the trace. `autods serve` says on startup
whether tracing is on, and warns when it is on without a key (LangSmith would otherwise
drop the traces quietly).

- **What is sent:** everything a node reads and writes, including the dataset profile
  (column names, statistics, a few sample values) and the generated feature code. Turn
  tracing off for data you don't want to leave your machine.
- **Projects:** normal runs go to `auto-ds-agent` (or `LANGSMITH_PROJECT`), the live eval
  scripts to `<project>-eval`, so experiments don't mix with real use.
- **Never traced:** the unit tests, whatever `.env` says (a process-wide switch in
  `tests/conftest.py`). The sandbox never sees the LangSmith key: its environment is an
  allowlist.

## Development

```bash
uv sync
uv run pytest                      # ~3 min; every LLM call is scripted, no API key needed
uv run pytest --cov                # with coverage (fails below 60%)
uv run ruff check src/ tests/ --fix
cd web && npm run lint && npm run test && npm run build
```

CI (`.github/workflows/ci.yml`) runs the same checks on every push, with no secrets: a
Python job (ruff and pytest with coverage), a web job (lint, test, build), and a Docker
job that builds the image and checks that it starts and serves the app.

## Known limitations

- **The sandbox is isolation, not security.** Generated code runs in a separate process with
  a timeout, a stripped environment (no API keys), an import allowlist and, on Linux/macOS, a
  memory cap. Run directly, it shares the filesystem and network with the host. The Docker
  image keeps generated code away from the host's files, but inside the container the code
  still runs as the same user as the web server, whose environment holds the API key: the
  stripped environment stops accidents, not code written to go looking for the key (a
  separate sandbox user would). The import check likewise stops accidental harm, not a
  determined adversary.
- **Generated feature code is batch-stateless.** It computes medians and categories from
  whatever frame it receives, so `best_pipeline.joblib` is for re-scoring batches (run
  `fe_code.py`, then align to the saved `feature_columns`), not single-row serving.
- **Only load `best_pipeline.joblib` files you created.** Like any pickle-based format,
  loading one executes code.
- **Feature code can differ between runs.** Current LLMs do not accept temperature 0. Given
  the same features, the model arena's results are identical on every run.
- **Cross-validation assumes independent rows.** The arena uses random (stratified)
  K-fold. On grouped or time-ordered data, such as countries measured year after year, a
  model is scored on years between ones it trained on, so the score is optimistic for
  forecasting (see `healthexp` under Evaluation). Grouped or time-ordered folds would fix
  this; the agent does not detect such data.
- **The selection rule tests only the top model.** The best mean must beat every simpler
  model on at least 4 of 5 folds, or the simpler one wins. Models ranked below the top are
  never tested against the winner, so a lower-ranked model can sometimes clearly beat the
  chosen one; the Results tab marks such comparisons "untested".
- **The LLM's feature code is not measurably more accurate than the fallback recipe.**
  Across 12 datasets: 3 wins, 6 ties, 3 losses (see Evaluation). What it adds that can be
  measured is judgment about leaks, and that judgment is not consistent.
- **The leak check looks at one column at a time.** A leak that is one-hot encoded into
  several columns passes, because each column alone correlates below 0.99 with the target.
  A leaky column that was already in the data only raises a warning, so the fallback recipe
  keeps it.
- **Some column names crash XGBoost and LightGBM.** Names containing `[`, `]`, `<` or
  special JSON characters make these models fail. The arena drops the failed model for that
  run instead of renaming the columns.
- **There is no retry on transient LLM errors.** A connection error in the router ends the
  run without a model. In feature code generation, it sends the run straight to the
  fallback recipe.
- **The agent sees a profile, not how the data was collected.** In the NYC taxi data, cash
  tips are recorded as $0, so "predict the tip" partly learns the payment method. Nothing
  in the column statistics says so, and the agent cannot know it.
- **Single user, local use.** One run at a time, no login. Keep it on your own machine
  (the Docker command publishes it on 127.0.0.1 only).
- **The narrow-screen drawer does not move keyboard focus** into the run list when it
  opens.

## Out of scope (v1)

Deep learning · NLP · computer vision · time series forecasting · multi-table joins ·
distributed training · exhaustive hyperparameter optimization.
