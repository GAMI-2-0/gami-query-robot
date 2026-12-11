# GAMI query-set robot

This repository is GAMI's copy of DESTINY's
[impact-case-1 inclusion robot](https://github.com/destiny-evidence/impact-case-1-robot-inclusion).
It adds one robot, the **query-set robot**. The robot checks every reference in a
DESTINY repository against one or more named search queries and records which
queries each reference matches. The original DESTINY robots
(`query-match`, `query-unmatch`, `prefilter`, `llm`) are unchanged and described
further down. GAMI does not use them.

## What it does

- **Queries are files.** Each `<label>.txt` in the queries folder is one search
  query, written in the Lucene/Elasticsearch `query_string` syntax that DESTINY's
  own search uses. The file name is the label, so `gami-inclusion.txt` produces
  annotations `search/gami-inclusion`. A small example is in
  [`examples/queries/`](examples/queries/).
- **The robot evaluates the queries itself.** It matches each query against the
  reference's title and abstract (`app/util/lucene.py`), reproducing
  Elasticsearch's behaviour: terms may match in either field, phrases and
  `"proximity"~N` phrases must match within one field, no stemming. A repository
  automation can't do this, because it can't see abstract text.
- **One record per reference.** For a matching reference the robot writes a
  single annotation enhancement. It holds one true/false annotation per query,
  each stamped with that query's version (a hash of its text). When a query or
  the title/abstract changes, the robot replaces the record; when a reference
  stops matching every query, the robot withdraws the record (tombstone).
  Unchanged references are skipped.
- **Query changes are applied everywhere.** On start-up the robot compares the
  current query set with the one it saw last (`QUERY_STATE_FILE`, required). If
  any query was added, edited or removed, it asks the repository to re-send only
  the references the change can affect: those the repository's own search finds
  for any current query, plus those carrying any tag this robot has ever written
  (so tags of removed queries are cleaned up too). No manual backfill is needed.
  `RECHECK_SEARCH_QUERY` overrides that search.
- **Trigger.** The robot is triggered by a repository automation that fires on
  any new abstract or bibliographic (title) enhancement. Its own annotations
  don't trigger it, so it can't loop. On a repository shared with non-GAMI
  content, set `AUTOMATION_REQUIRED_ANNOTATION` (e.g. a screener's
  `inclusion:gami`) so only references carrying that tag trigger it, including
  the moment the tag arrives.

## Running it

1. Register the robot in the repository and note its ID and secret.
2. Put the queries in `.configs/queries/<label>.txt`. GAMI's inclusion query,
   `gami-inclusion.txt`, is committed there. `.configs/` is otherwise
   git-ignored, so any new query file must be added with `git add -f`.
3. Create `.env.gami-query`:

   ```text
   ROBOT_ID=<robot id>
   ROBOT_SECRET=<robot secret>
   ROBOT_NAME=gami-query-robot
   BASE_URL=<repository API URL>
   ENV=<local|staging|production>
   INTERVAL_SECONDS=10
   BATCH_SIZE=50
   ANNOTATION_SCHEME_QUERY=search
   ROBOT_NAME_QUERY=GAMI query robot
   ENHANCEMENT_VISIBILITY=public
   MAX_FAILURE_RATE_QUERY=0.5
   SEARCH_QUERIES_DIR=/app/.configs/queries
   QUERY_STATE_FILE=/state/query-set.json
   # Optional, for a repository shared with non-GAMI content:
   # AUTOMATION_REQUIRED_ANNOTATION=inclusion:gami
   ```

4. Register the robot's automation with the repository. Print it with the
   settings above (the output is the body for
   `POST /enhancement-requests/automations/`):

   ```bash
   docker build -q -f Dockerfile.query -t gami-query-robot .
   docker run --rm --env-file .env.gami-query -v "$PWD/.configs/queries:/app/.configs/queries:ro" \
       gami-query-robot python -m app.query_set_automation
   ```

5. Start it with `./run-query-robot.sh`. The script builds the lightweight image
   (`Dockerfile.query`, with no ML dependencies) and runs it with the queries
   folder and a `state/` folder mounted. After editing a query, run
   `docker restart gami-query-robot`. The robot notices the change and
   re-checks the references it can affect.

Without Docker: `uv run --env-file .env.gami-query robot query`.

## Code changes compared with upstream

| File                                                       | Change                                                                                                                                     |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `app/robots/robot_00_query_set.py`                         | New: the query-set robot                                                                                                                   |
| `app/query_set_automation.py`                              | New: prints the automation to register                                                                                                     |
| `app/util/lucene.py`                                       | New: local evaluation of `query_string` queries                                                                                            |
| `app/util/query_set.py`                                    | New: loading, versioning and fingerprinting the query files                                                                                |
| `app/util/repository.py`                                   | New `request_search_enhancement` (used for re-checks)                                                                                      |
| `app/util/config.py`                                       | New settings `SEARCH_QUERIES_DIR`, `QUERY_STATE_FILE`, `RECHECK_ON_QUERY_CHANGE`, `RECHECK_SEARCH_QUERY`, `AUTOMATION_REQUIRED_ANNOTATION` |
| `app/__init__.py`, `app/robots/__init__.py`                | Register the `robot query` command                                                                                                         |
| `Dockerfile.query`, `run-query-robot.sh`                   | Lightweight image and run script                                                                                                           |
| `pyproject.toml`                                           | Adds `luqum` (Lucene query parser)                                                                                                         |
| `tests/test_lucene.py`, `tests/test_robot_00_query_set.py` | Tests                                                                                                                                      |
| `infra/`, `.github/workflows/deploy.yml`                   | Removed: DESTINY's own Azure deployment                                                                                                    |

Run the tests with `uv run pytest tests/test_lucene.py tests/test_robot_00_query_set.py`.

---

<!-- markdownlint-disable MD025 -- DESTINY's original README keeps its own title below -->

# Inclusion robot for DESTinY's climate and health map (impact case 1)

This repository hosts the code to classify the relevance of a reference using the models developed and evaluated
in [the project-specific repository](https://github.com/destiny-evidence/impact-case-1).

Currently, we are following a multi-step classification process to determine inclusion labels:

First, we apply a simple "cheap" model on _all_ references that match
our [climate and health query](https://github.com/destiny-evidence/impact-case-1/blob/main/ic1/query/revisions/query_20260408.py).
This model is tuned to have a very high recall (>95%). Although it has a low precision, it reduces the candidate set by
more than a half.

Secondly, we apply three LLM prompts to step-by-step improve the precision. The first _high-recall_ prompt is very
inclusive for identifying references on (climate AND (health OR mitigation actions OR adaptation actions)). Remaining
references are then passed to a second _balanced prompt_. Remaining references are finally passed to the third
_high-precision_ prompt to identify references on ((climate OR mitigation OR adaptation) AND health).

The LLM prompts can be configured to run in a majority vote mode. In that case, each prompt will be repeated until a
majority is reached. If you fixed the random seed and temperature, the seed will be offset on each iteration.

## Deployment notes

Configuration is controlled by `pydantic_settings` and is partially shared across all robots and partially specific to
each robot. These files are loaded by default in this order: `.env`, `.env.secret.shared`, `.env.secret`. You can
additionally add overrides by setting the respective environment variables. The designed use would be to have four
files: one shared and one per robot that is loaded into the environment variables before starting:

```text
# See .env.example.shared
.env.secret.shared

# Set individual robot IDs, etc; see .env.example.robot
.env.secret.robot-query-match
.env.secret.robot-query-unmatch
.env.secret.robot-prefilter
.env.secret.robot-llm
```

### Running a robot

First, [register the robots](https://destiny-evidence.github.io/destiny-repository/procedures/robot-registration.html).

```bash
# Set up shared config
cp .configs/.env.example.shared .env.secret.shared

# Place the secrets and IDs in the correct config files
cp .configs/.env.example.robot .env.secret.robot-query-match
cp .configs/.env.example.robot .env.secret.robot-query-unmatch
cp .configs/.env.example.robot .env.secret.robot-prefilter
cp .configs/.env.example.robot .env.secret.robot-llm

# Run the robots
uv run --env-file .env.secret.shared --env-file .env.secret.robot-query-match robot query-match
uv run --env-file .env.secret.shared --env-file .env.secret.robot-query-unmatch robot query-unmatch
uv run --extra transformer --env-file .env.secret.shared --env-file .env.secret.robot-prefilter robot prefilter
uv run --env-file .env.secret.shared --env-file .env.secret.robot-llm robot llm
```

### Prefilter model

`MODEL_PREFILTER` can be a `.sklearn` file or a Hugging Face model directory (needs the `transformer` extra). The
directory needs a `model_info.json` that sets `threshold`.

The deployed prefilter is a Hugging Face model. It is not in git: the deploy workflow downloads it from Azure blob
storage as a `.tar.gz` and bakes it into the image. Create the archive with the files at its root:

```bash
tar -czf prefilter-model.tar.gz -C path/to/weights .
```

Deploying needs:

- the `model_blob_url` Terraform variable, holding the full URL of the archive
  (`https://<account>.blob.core.windows.net/<container>/<blob>`). Terraform publishes it as the `MODEL_BLOB_URL`
  GitHub environment variable alongside the other `vars.*` the workflow uses — see `infra/github.tf`;
- the `Storage Blob Data Reader` role on that container (or account) for the GitHub Actions service principal, which
  authenticates via OIDC. The storage account is outside this stack, so this role is granted manually.

For local runs, point `MODEL_PREFILTER` at your model.

## Observability

With `OTEL_ENABLED=true`, each robot exports OpenTelemetry traces to Honeycomb over OTLP/HTTP. The ingest key and
endpoint come from `OTEL_CONFIG`, a JSON blob (see `.configs/.env.example.shared`); Terraform assembles it from the
`honeycomb_api_key` and `honeycomb_trace_endpoint` variables and injects it as a Container App secret.

Each robot reports to its own Honeycomb dataset, named `destiny-<task>-robot-<env>` — so
`destiny-query-match-robot-staging`, `destiny-query-unmatch-robot-staging`, `destiny-prefilter-robot-staging` and
`destiny-llm-robot-staging`.

One iteration of a robot's loop is one trace, rooted at a `robot.loop` span:

```text
robot.loop                       robot.task, app.batch.found, app.batch.id, app.reference.count
├─ POST /robot-enhancement-batches/          poll for work
├─ GET  <blob reference_storage_url>         fetch the batch's references
├─ …robot-specific work…
├─ PUT  <blob result_storage_url>            upload enhancements
└─ POST /robot-enhancement-batches/{id}/results/

prefilter: ─ prefilter.predict   one per sub-batch; app.batch.index, app.prefilter.included
llm:       ─ llm.prompt_round    one per prompt; app.llm.label, app.llm.included
             └─ litellm_request  one per completion (so one per majority vote), with gen_ai.* token counts
```

The HTTP spans come from httpx auto-instrumentation, which covers the repository client, the blob client and LiteLLM's
provider calls. LLM spans come from LiteLLM's own `otel` callback, which reuses the tracer provider set up in
`app/util/telemetry.py`. Idle iterations still emit a `robot.loop` span, carrying `app.batch.found=false`.

LiteLLM prompt span attributes (abstracts + prompts) are suppressed unless `OTEL_CAPTURE_LLM_CONTENT=true`; token counts, cost and model are reported either way.

## Development notes

### Build / test

```bash
# if needed, clear caches
pre-commit clear
# run checks on all files
pre-commit run --all-files
```

### Testing with local ODS

When running the open data system locally for integration testing you need overrides, remember to explicitly set the
override file in `dc up`:

```bash
docker compose -f docker-compose.yml -f docker-compose.override.yml up/down/ps
```

### Edit a model file

You can use any sklearn model from the `impact-case-1` repository. Make sure all relevant fields are actually set. In
case something is missing, you can edit the serialised model file like so:

```python
import joblib
import numpy as np

info = joblib.load("../impact-case-1/data/models/testing/inout/results/model/filtering/weights/model.sklearn")
info["classes_"] = np.array([0, 1])
info["threshold_"] = 0.02
info.pop("pipeline")  # drop pipeline, otherwise import errors
joblib.dump(info, "../impact-case-1-robot-inclusion/.configs/models/high-recall-svm.sklearn")
```
