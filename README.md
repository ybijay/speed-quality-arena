# Speed vs Quality Arena

Leaderboards tell you which model is smartest. They don't tell you which model is **good enough for
your task** at the speed and cost you need. The arena answers that: pick a task, and it races the same
prompt across several open-weight models at once, then shows time to first token, tokens per second,
total time, a quality score and the cost of the run, side by side, and names the best pick.

Built by Bijay for the Fireworks Ultra-fast Buildathon (Indie track, open-weight models only).

## How it scores

- **Speed**, measured on the client as a user feels it: time to first token (any token, reasoning
  included), tokens per second from the first token to the end, and total time.
- **Quality**, 0 to 100: half from automatic checks in the task's rubric (regexes, JSON schemas,
  Python syntax checks; generated code is never run), half from an open-weight model acting as judge
  (0 to 10; GLM 5.3 by default, set under `[judge]` in `arena.toml`). Results and reports say "Judged by"
  that model, as saved with the run. With `--no-judge` the rubric score stands alone.
- **Cost**, from the token counts the server reports and the prices in `arena.toml`.
- **Best pick**: the fastest model whose quality is at least 90% of the top score in that race.

## Setup (Windows, macOS or Linux)

You need [uv](https://docs.astral.sh/uv/). On Windows, in PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
git clone https://github.com/ybijay/speed-quality-arena.git
cd speed-quality-arena
uv sync
copy .env.example .env    # then put your keys in .env
```

On macOS or Linux use `cp` instead of `copy`. `.env` is gitignored; keys never go in `arena.toml`.

## The web page

```powershell
uv run arena web            # opens http://localhost:8000
```

Pick a task and models, then **Start race**. Each model gets a lane that streams its answer live
(reasoning in grey) with a running clock, time to first token and tokens per second. When all are
done you get the best pick, a quality-against-time scatter chart and a scoreboard; click a row to
see which rubric checks passed and the full answer. **Past runs** reopens any saved race.

`uv run arena web --host 0.0.0.0` lets other machines on your network open it.

**■ Stop** appears while a race or suite runs. It cuts off the models still answering (they show
"stopped before it finished"), keeps and grades the ones that finished, and saves the run marked as
stopped: a red "Race stopped" banner in the results and "STOPPED" in Past runs. A stopped suite keeps
the tests that finished and leaves out the one that was running. Closing the page stops the run too.

**✎ Your own prompt** (next to the tasks) races anything you type, up to 8,000 characters. There's no
rubric for it, so the open-model judge alone scores each answer; an optional note tells the judge what
a good answer looks like. It saves to Past runs and exports like any race.

**Export report** (next to Past runs) saves the run on screen, live or past, as one HTML file: the
cards, suite table, best-pick explanation, chart, scoreboard and score popups, with nothing to install
and no server needed. Open it in any browser or send it. From the terminal:
`uv run arena report` (latest run) or `uv run arena report <run folder name> -o report.html`.

To try the page without any API keys, `uv run python tests/slow_fake.py` serves it on port 8001
against simulated models. Nothing it shows is a real measurement.

## Run a race

```powershell
uv run arena tasks                       # coding, reasoning, summarizing
uv run arena models                      # who is configured, and who is ready
uv run arena race summarizing            # every enabled model
uv run arena race coding -m "GLM 5.3 Flash" -m "MiniMax M3" --no-judge
```

Each race is saved to `runs/<time>_<task>/results.json`, with each model's extracted answer.

### Keys: Fireworks Platform vs Nexus

They are separate accounts with separate keys, and both start with `fw_`:

- `FIREWORKS_API_KEY`: a **Platform** key from app.fireworks.ai. Needed for the named models and the judge.
  A Nexus key here fails with HTTP 403 "Your Nexus plan includes the Nexus router ... is not included".
- `NEXUS_API_KEY`: a **Nexus** key from nexus.fireworks.ai (Settings > API Keys). Only the
  "Nexus Auto" racer uses it. It sends model `auto`, which picks an open model per request; the
  scoreboard shows which one it picked, e.g. `Nexus Auto → glm-5p3`. Try it alone with
  `uv run arena race reasoning -m "Nexus Auto" --no-judge`.

### The full GenBench suite

Every GenBench test is also a task (`uv run arena tasks` lists them). To run all 14, one race after
another:

```powershell
uv run arena suite genbench              # or pick "Full GenBench suite" on the web page
```

It prints each test's scores as it goes, then a table per model: average quality, total and median
time, median time to first token and tokens/sec, and cost, plus the suite's best pick. Averages only
use the tests every model answered: a model whose `context_window` in `arena.toml` is too small for a
long-context test (Qwen3.6 on Ollama at 32K skips the 48K log) leaves that test out for everyone.
Long-context tests are graded by their rubric alone, since the log is too big to hand the judge.
Saved suites reopen from **Past runs**.

Under a suite's results, **Router check** asks how much routing wins on these tests, using the saved
scores only (no new calls). It compares the best single model, a "perfect router" that picks per test
in hindsight (best answer; cheapest or fastest within 10% of that test's top score), and Nexus Auto's
real result, over the tests Nexus Auto answered. The perfect-router rows are ceilings, not something a
real router can reach, since they see every answer's score first.

### Local model (Qwen4 on Strata)

The local racer is Qwen4 35B-A3B served by Strata (the Pascal build) on Blueboy, with a 64K context, so
it also runs the 48K GenBench log. Strata listens only on Blueboy's loopback, so Hanuman reaches it
through an SSH tunnel. Before a race:

1. **Start Strata on Blueboy** (in its own terminal; leave it open):

   ```bash
   cd ~/strata-qwen4-bench-20261212 && bash serve_blueboy.sh ollama
   ```

   This unloads Ollama's models while Strata runs and puts them back when it stops. Loading takes a
   couple of minutes; it's ready when `curl -fsS http://127.0.0.1:18100/health` shows `"loaded": true`.

2. **Open the tunnel from Hanuman** (a separate PowerShell window; leave it open, it prints nothing):

   ```powershell
   ssh -N -L 127.0.0.1:18100:127.0.0.1:18100 ubuntu-llm
   ```

   Use whichever SSH alias reaches Blueboy (`ubuntu-llm` or `blueboy`). Check it from Hanuman with
   `curl.exe -fsS http://127.0.0.1:18100/health`.

3. **Race** as usual (`uv run arena web` or `uv run arena race ...`). The arena checks `/health`
   first; if Strata or the tunnel isn't up, the Qwen4 lane fails at once with "not ready" instead of
   waiting for a timeout. The address comes from `STRATA_BASE_URL` in `.env`
   (default `http://127.0.0.1:18100/v1`).

When you're done, press Ctrl+C in the Strata terminal and the tunnel window, then run `ollama ps` on
Blueboy to confirm the Ollama models came back.

Qwen4 thinks before it answers. To race it with thinking off, uncomment its `extra_body` line in
`arena.toml`. The previous racer, Qwen3.6 on Blueboy's Ollama (`OLLAMA_BASE_URL`), is still in
`arena.toml` with `enabled = false`; both have
`group = "blueboy-gpu"`, and models in the same group are either-or: picking one unpicks the other on
the page, and a race asking for both is refused.

## Adding tasks and models

- **Models**: add a `[[models]]` block to `arena.toml` with its Fireworks model id and prices.
- **Tasks**: `tasks/tasks.toml` maps a task name to a test in GenBench's test-pack format: a prompt
  plus a rubric of checks. `tasks/arena/pack.json` holds the arena's own tests; `genbench:<pack>` uses
  one that ships with GenBench.

## Credits

The test-pack format, the coding and reasoning tasks, and the automatic grading engine come from
[GenBench](https://github.com/ybijay/genbench), Bijay's benchmark for local models on Ollama. The arena
uses it as a pinned dependency rather than a copy.

MIT licensed.
