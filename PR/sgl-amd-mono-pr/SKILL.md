---
name: sgl-amd-mono-pr
description: Write, open and review pull requests for sgl-project/sgl-amd-mono (AMD monokernels for SGLang). Covers the repo's Motivation / Modifications / Accuracy Tests / Speed Tests and Profiling / Checklist template (each section's prose capped at 100 words, detail in tables) and the checks the glm53 / glm53_flash code owner @jhinpan applies in review, drawn from his reviews of about 45 PRs. Use when opening, drafting, or rewriting an sgl-amd-mono PR body or title, when self-reviewing a branch before asking for review, or when reviewing someone else's sgl-amd-mono PR, especially monokernel work on MI355X (glm53_flash, glm53, deepseek_v41, minimax, qwen).
---
# sgl-amd-mono PR Description and Review

Two uses: **writing** a PR (the sections below, in order) and **reviewing** one, your own before you ask for review or someone else's ([Reviewing a PR](#reviewing-a-pr)). Both rest on how the code owner reviews, so read that section first even when only writing.

## How the code owner reviews

`@jhinpan` owns glm53 and glm53_flash (`.github/CODEOWNERS`) and reviews most monokernel PRs. His habits decide what a body needs:

| Habit | What it means for the body |
| --- | --- |
| He reruns the PR on his own node: kernel tests, e2e, `time_layers.py`, GSM8K, AgentX, and he lays his numbers next to the body's (#69, #73, #74, #100, #133) | Every number needs the command and the commit that measured it. A number that does not reproduce becomes a change request (#71) |
| He reads the body as the squash commit message (#27: "Requesting changes, PR text only") | The body describes only the code that lands, at the head. Tables from older heads, from a sibling PR's kernel, or from code reviewers cannot see are rejected (#22, #23, #27) |
| He breaks the change on purpose: never selects the new build (#141), scales a weight by 1.1 (#23), removes a condition (#193), negates an input (#68) | Each test must fail when its path breaks. Give the negative control in the body |
| He audits every config the spec now accepts: each TP, draft-token count, checkpoint, KV dtype, and what `auto` resolves to (#129, #133, #268) | Results for each, or a startup refusal, or a **Not covered** line |
| He checks the toolchain the image really ships: FlyDSL, AITER, Triton, SGLang commit (#177, #288) | Name the image tag and the versions; an API missing from the image's FlyDSL blocks the PR (#177) |
| He reports "Verified", "Requested changes" (each Blocking or Not blocking), "Suggested path", "Not verified" (#177, #268) | Answer every Blocking item in the next push. Not-blocking items may go in a follow-up PR if you say so (#68) |
| He withdraws requests his own run settled (#133), scopes approvals to the files he owns (#193), pulls in cross-reviewers (#85, #86), and may push a fix himself (#66, #177) | Reply per item; do not argue a settled one again |

Small, scoped PRs get a bare "LGTM" (#189, #210, #228). Large ones get the full rerun.

## The template

The repo ships a template (`.github/pull_request_template.md`). Use its sections, in this order, and nothing else:

1. **Motivation**
2. **Modifications**
3. **Accuracy Tests**
4. **Speed Tests and Profiling**
5. **Checklist**

Drop the template's HTML comments and its **Review and Merge Process** section; merged PRs keep neither. A short **Not covered** section before Checklist is allowed when the limits do not fit in Modifications (#56 does this).

The comments are still the requirements; reviewers quote them ("as the template asks"):

| Section | The template's comment |
| --- | --- |
| Accuracy Tests | "If this pull request changes kernel or forward code, give accuracy results with the monokernels on and off, on the same server." |
| Speed Tests and Profiling | "If this pull request affects speed, give per-user decode results with the monokernels on and off, including past the largest width." |

"Past the largest width" means a control point: a load where every step is wider than the monokernel runs, so both sides run SGLang's path and must match. It bounds the run-to-run noise of the other points (#95's "off (control)" rows, #71's c16 MTP3).

## Write for a reviewer who has not read the code

This rule outranks the rest. The code owners (`.github/CODEOWNERS`) review every model's PRs, and they did not write your stage. Every symbol they must look up is a reason to put the tab aside.

**Open Motivation with what the user of the server sees,** in plain words, before any symbol: the step that runs SGLang's path instead of the monokernel, the fault, the slower TPOT. Then the cause, then the fix. #61 is the model: it opens with "a false fail-stop" and the 3-in-5 cold boots that died, and only then names `fcntl.flock` and the deadline.

| Symptom | Fix |
| --- | --- |
| The first sentence names a kernel stage or a private function | Move it down. Open with what fails or what is slow. |
| One sentence carries three or more symbols | Split it, or say what two of them do |
| Following it needs another file open | Say what that file does, in words |
| The design arrives before the problem | Reverse them: problem, cause, fix |

Simple means fewer unexplained symbols, never vaguer claims. The measured-numbers rule below is not relaxed by this one.

## Simple English

Short sentences, common words. If a sentence needs a second read, split it or use a plainer word. The repo's own bodies read this way: "A launch whose wait times out stops", "The kernel does not change."

## The 100-word rule

Each section's **prose** is capped at 100 words. Tables, code blocks and the Checklist do not count.

Merged PRs here often run 10,000+ characters. Do not copy that length: copy what they *cover* (bitwise coverage, every TP, past the largest width) and put it in tables. When a section runs long, move detail into a table; do not shave words evenly off every sentence.

## What each section carries

### Motivation

What the user sees, why the current code costs or breaks it, and what this PR changes. End with the dependencies:

- **SGLang:** the exact commit, plus any SGLang PR the plugin needs (`sgl-project/sglang#NNNNN`). The checklist asks for this, and a reviewer cannot rerun anything without it.
- **Stacked PRs:** "Depends on #N. This branch is stacked on it, so review only the last commit, `abc1234`." (#51)
- **Merge order** against other open PRs on the same model, when they touch the same files (#62). Two PRs that edit one table (a per-TP width table) agree on its final form, and the one that lands second carries the other's cap (#129, #133).
- **No carried commits.** A branch that holds another PR's commits lands them under this title when squashed (#133: #123's MXFP4 code inside a widths PR). Rebase them out, or stack and say so.

### Modifications

One bullet or one short subsection per change, by file, saying *what changes in behaviour*, not restating the diff. Things reviewers here always look for:

| Item | Say |
| --- | --- |
| Which steps the monokernel now runs, and which still run SGLang's path | Name the forward modes, widths, TP sizes, and the fallback condition |
| New SGLang internals read | Each one is declared in the module's `SGLANG_READS`; `test/unit/test_contract.py` checks them on CPU |
| New `Requirements` (`server_args`, `env`) or `features` on the `MonoSpec` | One line each, with the reason SGLang's path is needed otherwise |
| Kernel change | Whether any value changes. "Bitwise equal to `main`" is a claim to prove in Accuracy Tests. |
| Scratch / layout change | Bytes, and what it costs in KV-pool tokens if it moves free memory (#62) |
| Fault-injection site numbers | Whether `SGLANG_AMD_MONO_FAULT_INJECT`'s site numbers move |
| A new launch, or new waits on another workgroup or GPU | Its fail-stop (below) |
| Test changes | Which test, and its negative control: "with X broken, the check fails" (#62, #60). A test that finds a bug only by its fault also compares the values (#97: a torch top-k against the selected pools) |
| A new config path (state dtype, checkpoint, launch kind) | A `test/e2e` case that serves it. The code owner breaks the path's selection and expects a test to fail: in #141 `_build` never picking the bf16 build still passed every unit test |
| Every config the spec newly accepts | List them: TP sizes, draft-token counts (2, 3, 5), checkpoints that share a `WIDTHS` table, KV dtypes, and what SGLang's `auto` resolves to. Each gets results, a refusal in `_config_disable_reasons` / `_model_disable_reasons`, or a **Not covered** line. Misses: #129 (GLM-5.2 also built at TP2; MTP with 2 or 3 draft tokens crashed at startup), #133 (`native_fp4` reached 16 rows), #268 (FP8 KV admitted for the MXFP4 checkpoint too) |
| Builds the PR does not target | Say they are unchanged, and prove it: the same ISA / LLVM IR as the base (#311). In #133 the reviewer diffed the IR and found the already-served 8-row launch changed |
| Registers and LDS | VGPR spills and static LDS before → after for each changed build (#22, #27, #311). A spill on a config that does not ship (TP4 for GLM-5.3) is acceptable when said (#69) |
| A tensor bound to a build | The bound tensor's dtype and shape are checked against the build key, so a mismatch fails at startup instead of reading the wrong element size silently (#268: `kv.dtype` against `kv_fp8`) |
| A work split across CTAs | It is a partition: each task runs once. Put the split in a helper (`layout.py`) with a unit test (#268: 16 down tasks ran twice at TP4) |
| A mechanism added for speed | Its own measured gain, or remove it (#22: `warm_mailboxes()` ablated to no gain). Ops that do not change the output go too (#268: an `_fp8_roundtrip` before `cvt_pk_fp8_f32`) |
| Shared code (`common/`, another model's stage) | Do not copy `common/` logic into a model file; it drifts (#22: a copied list of guard error words). Say that other models' code is unchanged by a shared edit (#186: `gemm_coll.py` and `kimi_k31`) |
| An SGLang feature that reads the step's outputs | Hidden-state capture, graph capture vs eager calls, the logits processor: say each is handled or refused (#23: `return_hidden_states` got layer 44's un-normed rows) |
| An SGLang env flag the kernel matches | In `requires.env` and `SGLANG_READS` (#22: the router tie order) |
| Config values at their limits | Large and infinite values, int32 wrap, and a test above the limit (#61: `--watchdog-timeout` above 10,995 wrapped, `inf` raised `OverflowError`) |
| Startup | `_build` logs the built widths and the fallback (#129); paste the startup lines that list the steps the server runs (#71, #133) |

**Fail-stop for every new launch.** AGENTS.md's invariant: every wait on another workgroup or GPU runs inside the guard (`common.guard`), with a deadline below SGLang's watchdog, and a failed wait flags every peer and stops the launch on every rank. The code owner requests changes when a launch has none (#186: `TestMonokernelFault` served only the narrow launches). Give each new launch:

| Item | Say |
| --- | --- |
| Guard | The kernel body inside `guard.scope(guard.Guard(...))`, the host writing the deadline into the epoch buffer, and the fault site and `after` in the build key (`key_tuple` of the build's arguments) |
| Test | A `test/e2e` case with `SGLANG_AMD_MONO_FAULT_INJECT=rank:site:after` on a server that runs the launch (its flags, enough requests to reach it: #186's wide launch needs at least 3), `--watchdog-timeout 20`; every rank stops, no token of the failed step reaches the client, and the only faults are at `0x0` |
| Site | A launch every step runs, past the warmup and graph-capture launches (`after`). GLM-5.3-Flash's layer 3 is a DSA layer, so a wide step's first launch is seam `a`; the KDA `t1=0` build runs only at warmup, and a stall there never fires (#186's first try) |
| Cost | The guard adds a deadline check to every wait: time the launches before and after (#186's wide launches: +0–3% a launch) and re-measure the speed rows if it moves them |
| New model | Its `.github/CODEOWNERS` line and README row |

**Tests that pass when they should fail.** The code owner reads the test code, not only its result:

| Defect | Fix |
| --- | --- |
| A NaN passes a bound: `max(0.0, nan)` is `0.0` (#133 `check_split`) | `assert torch.isfinite(x).all()` before the bound |
| The script runs fewer rows than `--rows` asks (#133: `check_topk.py` ran 8 rows at `--rows 16`) | Assert the rows built: `len(mixed) >= width` |
| Only writes, replays, finiteness or verify == decode are checked (#268, #311) | Compare values with a reference. For a quantized cache: the FP8 launch equals the bf16 launch on `cache.to(e4m3).to(bf16)`, bitwise (#268) |
| The oracle restates the implementation (#22: `own` in `check_layer.py`) | Compare with an independent result: AITER, torch, SGLang's forward |
| A bound with little headroom (#23: a 1.1× weight error caught near the limit, missed on one of three layers) | Tighten it, or check the earlier tensor directly |
| A check skips silently (#23: `if v is None: continue`) | Fail, or report the skip |
| A new width or TP has no reference check (#129, #311) | A kernel reference check at each new width and TP, with partial live rows on a wide launch (`--rowsets p0,p1,p2,p3`) |
| The test re-implements SGLang's check (#22, #27: `unmet()`) | Call SGLang's own (`monokernel_disable_reasons`) |
| A test patches FlyDSL internals (#177: `JitFunction._build_full_cache_key`) | Test the contract through public APIs; update docstrings that describe removed code |
| A kernel test needs an out-of-tree patch (#75) | It passes as committed |
| `test/unit` fails to collect on a CPU host (#23, #66: a module-level AITER import) | Import GPU-only modules where used, or skip without a GPU |
| A strict check was loosened to pass (#311) | Fix the cause at its source and keep the check strict |
| A Fix PR's test | Show it failing on `main` (commit, failing cases, the toolchain that exposes it) and passing on the branch (#54, #288) |

### Accuracy Tests

The template asks for results **with the monokernels on and off, on the same server stack**. Name the setup first: GPU, image tag, SGLang commit (and PR stack), checkpoint, TP. Then the evidence, strongest first:

| Evidence | Tool |
| --- | --- |
| Launch equals a reference bitwise | `test/kernels/<model>/check_layer.py`, via `test/kernels/test_<model>_kernels.py` (8 GPUs, TP2/4/8) |
| Layer check against SGLang's forward | `SGLANG_AMD_MONO_CHECK=1`: checks, violations, worst cosine |
| End to end | `test/e2e/test_<model>_server.py` cases passed |
| Task accuracy | GSM8K (or the model's eval) on vs off, same flags, with spec accept length if MTP |
| Long-context accuracy | RULER2 NIAH at 640K on vs off: `mv_niah_basic` × 20 and `mv_niah_hard` × 100 (below). Required next to GSM8K, never instead of it |

State a small accuracy move instead of hiding it: "0.912 on vs 0.907 off, one scoring pass each". When the interval spans 0, write "no difference resolved", never "does not change" (#141: 640K `mv_niah_hard` at [−12.1, +6.1] points).

**Pair every eval by question.** GSM8K on vs off gives the McNemar exact test: the discordant counts (on right / off wrong, and the reverse) and p (#22, #27, #129). At p near 0.1, run a second pass (#133: 8 lost, 3 gained, p = 0.11). AIME: 4 samples a problem, paired bootstrap by problem (#71).

**Evidence from the head, on the CI's checkpoint.** Rerun on the head commit and on current `main`, not on an older base (#133, #268: "merge main before the final run"). Random-weight kernel checks do not replace the CI checkpoint (#133: GLM-5.3 FP8). Attach the logs of the unit, kernel and e2e runs, not only the counts (#123, #126), and the unit counts against the base with the base's known failures ("277 passed, `main` 265; the same 2 contract failures", #73).

**Say the eval's concurrency.** `few_shot_gsm8k` sends 128 requests at once by default, past every width (#129). Run accuracy at a load that keeps the steps inside the widths.

| Extra eval the code owner asks for | Flags |
| --- | --- |
| GPQA Diamond | `--max-tokens 65536 --n-repeats 1` (#123, #126); `run-ci-extra` adds it in CI |
| AIME26 (or AIME 25 + 26) | `--max-tokens 65536 --n-repeats 4` (#123, #126) |
| One coding eval, for a new checkpoint | SWE-bench Verified or LiveCodeBench (#123, #126) |
| Decode against prefill | Logprob KL on fixed prompts (SGLang's k3 estimator), on and off (#27, #71) |
| A new checkpoint's layer check | `TestMonokernelCheck` with the model path set, including the `layer.topk_*` results past 2048 keys (#123) |

**Accept length.** A drop in every run with the monokernel on needs an off/off spread to show it is noise (#268). Under real acceptance, a lower accept length confounds TPOT: show acceptance is unchanged, or give a real-text TPOT A/B; "(noisy)" is not an answer (#311).

A new config path (#141's bf16 state) also gives one `SGLANG_AMD_MONO_CHECK=1` run on that config: the spec's `Numerics` bounds were measured on the old one. For long-horizon correctness the code owner has asked for AIME (25 + 26) and GPQA next to GSM8K (#100; #71's review ran AIME at 4 samples a problem, paired by problem); `run-ci-extra` adds GPQA in CI.

An accuracy run or e2e test counts only for the steps that reach the kernel. Rows a step = requests × draft tokens (MTP3: 4, MTP5: 6), so with a largest width of 8, MTP3 runs 2 requests at a time and MTP5 runs 1. At 12 requests, #71's `TestMonokernelMtp` put about 14% of the verify work on the kernel, and its accept-length bound could not fail (the code owner's request 2). Say what share of the steps ran the kernel, and make each bound one that fails when the kernel path breaks.

Accept length is evidence only with real acceptance. AgentX's golden accept length (`SGLANG_SIMULATE_ACC_LEN`, `SGLANG_SIMULATE_ACC_METHOD=match-expected`) fixes it regardless of the verify, so it says nothing about correctness.

**Long context: GSM8K plus RULER2 at 640K.** A PR that changes kernel or forward code of a long-context model (glm53_flash, glm53, deepseek_v41) gives, with real acceptance and on vs off: GSM8K, 640K `mv_niah_basic` × 20, and 640K `mv_niah_hard` × 100. GSM8K prompts are shorter than the DSA index top-k, so every key is selected and the sparse selection is not tested; some paths run only past 262,144 tokens (#97's score-tile loop: RULER at 300K 0.673 on `main`, 1.000 with the fix), and AgentX contexts pass that length (#71: 178 of 312 requests at concurrency 1; #186's AgentX at concurrency 32: P99 762K, longest 807K). The code owner asks for RULER2 "at the longest input you benchmark", at sgl-eval's default of 100 samples a subtask (#123, #126, #129), and in #141 read the 640K 100-sample interval. Run it as follows:

| Item | Setup |
| --- | --- |
| Required | sgl-eval `ruler2`, `--ruler2-seq-len 640000`, thinking on (`--chat-template-kwarg enable_thinking=true`), `--max-tokens 8192`, `--num-threads 4`: `--ruler2-tasks mv_niah_basic --ruler2-dataset-size 20`, and `--ruler2-tasks mv_niah_hard --ruler2-dataset-size 100`. 640K passes every long-context path that 300K does (past 262,144 tokens and 98,304 keys), so 300K is not required. |
| Extra, for a PR that changes the DSA key selection (top-k, pool select, #188) | The four tasks `mk_niah_basic mk_niah_hard mv_niah_basic mv_niah_hard` × 20 at 300K and 640K: they read different retrieval patterns. A hard task that moves at 20 samples is rerun at 100 (#188: 640K `mk_niah_hard` 100 → 85 at 20 samples, 88.00 → 88.00 at 100). |
| Tasks | RULER2 has 8 NIAH tasks (mk and mv, each basic / easy / medium / hard). The required set is `mv_niah_basic` and `mv_niah_hard`; the extra set adds `mk_niah_basic` and `mk_niah_hard`. `mk_niah_basic`: the context is all "the special magic number for KEY is a 10-digit number" lines, give one key's number (about 100%). `mv_niah_basic`: the same, but the key has 4 numbers, give all 4 (96–100%). `mk_niah_hard`: the context is MMLU questions labelled "Question <random number>", solve one by its number, 5-shot, exact A–D (85–100%). `mv_niah_hard`: each number labels 4 questions, copy "the 3rd Question X" word for word (30–65%). The basic tasks sit near 100 with little noise, so a broken kernel (wrong DSA keys, a bad state, a wrong digit) shows in 20 samples; the hard tasks catch smaller losses but swing about 15 points at 20 samples. Do not drop to hard only: `mv_niah_basic` sits near 100, so one wrong digit or key shows in 20 samples, while `mv_niah_hard` catches smaller losses only at 100. `mk_niah_basic` is the easier half of `mv_niah_basic`, and `mk_niah_hard` swings too much at 20 samples to add to `mv_niah_hard`. |
| `mv_niah_hard`, 100 samples | 20 samples do not resolve this task: #98's off moved 64.72 → 50.00 between two identical runs, and #141's 640K run moved 41.67 → 20.16. Even at 100 samples, two runs of one build differ by 2 to 3 points (#141). Report both scores, the samples each side scores higher, and on − off with a paired bootstrap 95% CI over the samples. |
| Samples, not seeds | `--seed` changes only the sampling seed; the dataset is fixed, so every seed asks the same 20 questions. More seeds average sampling noise on those 20 and do not replace 100 samples. |
| Sides | Off and on at once, on GPUs 0–3 and 4–7, the same server flags (`--max-running-requests 8 --cuda-graph-max-bs-decode 8`, 4 requests at a time, so every step up to the largest width runs the kernel). Accuracy does not depend on the GPU set, so there is no swapped round. Repeat the 100-sample run only to size the noise when on and off differ by about that much. |
| Datasets | sgl-eval generates each length's dataset into `~/.cache/sgl_eval/ruler2`. Two servers generating one dataset at once corrupt it (`FileNotFoundError` in a `.partial` directory): give each side its own `HOME`. |
| Datasets, one copy | Generate a length's dataset once and copy it into both sides' `HOME`, so the two sides answer the same samples. Generation needs `sgl-eval[longcontext]`, and runs a subprocess with the `python` first on `PATH`: put the sgl-eval venv's `bin` first for that command only (`/opt/venv/bin/python` gives `No module named 'sgl_eval'`, reported as the missing-extra hint). |
| Time (GLM-5.3-Flash, TP4, MI355X) | 20 samples: about 3 min at 300K, 8 min at 640K; the four tasks at 640K about 35 min with the dataset generation; 100 samples of `mv_niah_hard` at 300K about 18 min with the dataset generation. Server start about 2–5 min |

Lay the section out as #188 does: prose, then these tables in this order. One value a cell; never pack several tasks or lengths into one cell with slashes (#186's first body did, and read badly).

| Table | Rows × columns |
| --- | --- |
| Setup | `Item \| Setup`: Stack (GPU, TP, image, SGLang and AITER commits, this branch's commit), End to end (checkpoint, MTP, KV dtype, DSA backend, state dtype, flags, the GPU set of each side), GSM8K settings, RULER2 settings |
| Tests | `Test \| Result` (or `Kernel check \| Rows, context \| Result`): kernel checks, `test/unit`, e2e cases, negative controls |
| GSM8K | Rows off and on (or `main` and this PR); columns Accuracy (correct / 1319) and Accept length |
| RULER2, 20 samples | Rows the tasks (`mv_niah_basic`, or the four with their mean), then Accept length; columns off and on per length |
| RULER2, 100 samples | Rows `<task> at <length>`; columns off, on, on − off (paired bootstrap 95% CI), samples higher on / off |
| Command | One `bash` block with the RULER2 command |

### Speed Tests and Profiling

The template asks for **per-user decode, on and off, including past the largest width** (where both sides run SGLang's path and must match). Name the setup (image, SGLang commit, flags, workload, rounds), then tables:

| Table | Columns |
| --- | --- |
| End to end | Concurrency, off, on, change. Median TPOT (ITL in parentheses), or AgentX P90 interactivity and tok/s/GPU. A Perf PR on a served path adds a `main` column: off, `main`, this PR (#22, #23) |
| Kernel only | `test/kernels/<model>/time_layers.py --kind <kind> --rows ...`, µs a launch, `main` → this PR |
| Against SGLang's kernels | For a new checkpoint, TP or width: SGLang's kernels for the step (`fused_moe`, `gemm_afp4wfp4`, ...) against the launches that replace them, with one decode step's profile trace each (#123, #126, #129) |

Say the run-to-run spread when it is comparable to the gain ("c1 screens at 900 s move by several percent between identical runs", #56).

**Fixed-length serving follows the AgentX rules too.** A fresh server per side, one server on the node at a time on idle GPUs, and two rounds with the second in reverse order (off on, on off), or both at once with the GPU sets swapped; say which (#22, #129). A single round is labelled as one; an A/A run sizes its noise (#268, #68). Flush the cache before each point and send a warm-up wave (#73). Also run the CI's setting: random 8,192 in / 1,024 out, range ratio 0.8, concurrency 1 to 16 (#123).

**Check the arithmetic.** µs a launch × launches a step should explain the step gain; when the end-to-end gain is smaller, say why (#133: 157.0 µs × 79 = 12.4 ms against SGLang's 12.2 ms step). Name the head of every table, and re-measure on the final head (#23).

| Kernel timing | Say |
| --- | --- |
| Positions | Just below and above each tail or threshold (2,047 / 2,049 / 8,190, #27), and long contexts (128K, 256K, 384K, #100) at each row count |
| Runs | Three runs a side, alternating, the median (#100); two passes in opposite order (#73). A bitwise or "no difference" claim needs two runs a tree (#74) |
| Stacked PRs | Both changes: against the parent PR, and the stack against `main` (#69) |
| AgentX by context | The gain per context bucket (below 64K, 192K and above), with the reason where it shrinks (#68, #69) |
| MTP | The measured accept length next to the golden one, and cycle = accept length × median TPOT (#73) |

Give the covered widths, not only the control point: #141's body had concurrency 16 only, and the code owner asked for off → on at concurrency 1 and 4 too.

**Say the acceptance in the prose.** When the speed runs use golden acceptance (`SGLANG_SIMULATE_ACC_LEN=3.56`, `SGLANG_SIMULATE_ACC_METHOD=match-expected`), say so in the Speed Tests text next to the tables, not only in the command block, and say the accuracy runs use real acceptance (#186).

**Explain every difference between columns.** One MTP depth for every column of a table, or a sentence why not: in #268, off at MTP5 against on at MTP3, at one concurrency only, drew "is it a typo or designed?"

**AgentX.** The code owner (`@jhinpan`) reruns AgentX tables and asks for everything below when it is missing (#71, both reviews):

| Item | Say |
| --- | --- |
| Same-configuration A/B | Same image, flags and MTP depth. Run off and on one at a time, or at the same time on GPUs 0–3 and 4–7 with a second round that swaps the sets; one round on one node shares HBM, fabric and power. Never off from another node or day. A best-against-best row (off at MTP5, on at MTP3) may be added as a separate row, never in place of the same-MTP pair (#98). |
| Window | 3,600 s, as InferenceX runs it. Name it: 900-s windows move by as much as the gain. |
| Columns | P90 interactivity (1 / ITL p90), P90 E2E-normalized interactivity, P90 TTFT, total tok/s/GPU, and requests completed by each side (a side that finishes more turns in the window shifts the P90s) |
| Control point | One concurrency past the largest width (see the template's comment above) |
| Server command | In a `bash` block: the full `launch_server` line and every exported env var, `SGLANG_SIMULATE_ACC_*` included. Say that off drops `--monokernel-backend amd`. |
| Client | aiperf version and source commits (InferenceX and its `utils/aiperf` submodule), and the full `aiperf profile` line in a `bash` block |
| Aggregate JSONs | The aggregate JSON of each point (`*_local-mi355x.json`), each in its own collapsed `<details>` block in the body (`<summary>Concurrency 16, off</summary>` and a `json` code block), not a gist link. About 5 KB a point, well under the body's 65,536-character limit |

When the points differ only in a few values (concurrency, MTP depth, golden accept length), give one point's commands and a table of the differences.

When the code owner's rerun disagrees because it used shorter windows, keep the 3,600-s target rather than rerunning at their window. Give the commands so the two runs can be compared.

A metric the change should not move (TTFT for a change to verify launches only) that moves shows the noise of the setup; give a replicate pair so that its size is known (#100).

### Checklist

Copy the template's five items. Tick what holds; for an unticked item say why in parentheses, e.g. "(No new model.)" (#60).

```markdown
- [x] `pre-commit run --all-files` passes.
- [x] Tests under `test/` cover the change.
- [x] The SGLang commit or PR this was tested against is named above.
- [x] Accuracy and speed results are attached when kernel or forward code changes.
- [ ] A new model adds one line to `.github/CODEOWNERS` that names its owner. (No new model.)
```

## Rules

- **Never hard-wrap the body.** One line per paragraph. GitHub soft-wraps; the commit message still wraps at 72.
- **Measured numbers, never adjectives.** "2.534 → 2.433 ms (−4.0%)", not "faster".
- **Every number in the prose is in a table,** with the command that measured it. #98's Motivation gave 183 µs for the per-row MoE at 16 rows, and no table showed it.
- **State a slower cell,** with its size and whether a threshold would avoid it (#100: 4 rows at pos 8191, +2.4%).
- **One variable.** On and off share an image, SGLang commit, checkpoint, TP and flags except `--monokernel-backend amd`; say so.
- **Never write "arm".** Say "off" / "on", or "`main`" / "this PR".
- **Name the statistic** in every header: median TPOT, P90 interactivity, mean TTFT.
- **Name the thing:** the stage, the `SGLANG_READS` key, the env var. A reviewer greps for it.
- **Arrows read old → new** (`main` → this PR, off → on), as every merged PR here does.
- **No new env flag per optimization.** A verified faster path replaces the old one; the shape or config check picks the fallback.
- **One change per PR.** A fix that does not need the feature (#71's decode fault past 262,144 tokens) goes in its own `[Fix]` PR, merged first (#97).
- **Only what the server builds.** A large diff draws "trim it to the necessary changes or split it" (#186). Remove the dev toggles, A/B switches and kernel variants the server never builds before asking for review.
- **A Fix PR's Motivation says what users saw,** wrong tokens with no fault included: #97's reviewer asked to add that `main` scored 0.673 at 300K without an error.
- **A compiler workaround links its issue** (FlyDSL, LLVM) in the code comment, so that a maintainer knows when to remove it (#97).
- **Test on upstream SGLang.** Name the commit, and each open SGLang PR the change needs; a stack of unrelated AMD PRs is not a setup the code owner can rerun.
- **Refuse at startup.** A server setting the monokernel cannot run is a config disable reason (glm53_flash: `_config_disable_reasons` in `spec.py`), with a unit test, not an error at the first step.
- **Read declared SGLang attributes directly.** When SGLang declares one with a default, `getattr(x, "name", None)` hides a rename that `SGLANG_READS` would catch.
- **Check what the change relies on in SGLang.** If the kernel depends on an SGLang behaviour (#100: a verify request's page-table row repeated for each of its rows), add a check that fails when SGLang stops doing it.
- **Tests import the server's constants** (`GROUPED_FROM`), never restate them (`rows > 8`), so that the tests build what the server builds (#98).
- **Code comments say what the code cannot show** (#43–#46 trimmed the rest). Never where a change came from or why the diff is right. New docstrings are held to that too (#23: 73 added lines); a docstring does not restate the PR body (#61).
- **The body states facts the diff and the pins support.** "`kv_cache_dtype` is listed in `SGLANG_READS`" when it is not (#268), "AITER pins 0.5.2" when only AITER `main` does (#177), "tie" for an 8.8% slower cell (#129): each is a change request.
- **APIs exist in the image's toolchain.** Check each FlyDSL / AITER / Triton call against the versions the SGLang ROCm image and the CI image ship, and the image a package pins (`muse_spark/compat.py`). Split a change by what today's runtime supports rather than adding a version fallback (#177).
- **A clean rebase can still be wrong.** After a rebase with no textual conflict, check that the branch uses `main`'s current APIs (#73: `rt.launch` left where `main` moved to `rt.dispatch`; #75).
- **No dead code.** A branch or option with no caller on `main` and no test goes (#133 `DEDUP4`, #311 `DN_SHARED`, `split_acc_head`).
- **Assert what the change relies on.** An invariant the code now needs gets an `assert` (#68: every shared-expert tile in round 0); a value written in two places gets one named constant (#68).
- **Small things the code owner flags:** non-ASCII in source (#74: `≤`), `except ImportError` where `ModuleNotFoundError` is meant (#25), stage builders in a 4,000-line `kernel.py` (#22, #23, not blocking: plan a split).
- **Docs move with the code.** Each model package has a `README.md` stating its widths, TP sizes, caps and the Testing commands (`test/kernels` included, a `time_layers.py` line); update its rows when widths, TP or state dtype change, and name the SGLang PRs it needs under Requirements (#68, #123, #126, #129, #133, #141). The CI warns without the README (#268).

## Title

Checked by the required `Check PR title` workflow (`.github/workflows/pr-title.yml`):

```
[Type] scope: Title
[Type] [Hardware] scope: Title
```

- **Type:** `Feat`, `Fix`, `Refactor`, `Perf`, `Doc`, `Test`, `CI`, `Chore`.
- **Hardware:** optional, one uppercase tag without spaces. Here it is `[MI355X]` for gfx950 kernel work; `[AMD]` adds nothing in an AMD-only repo.
- **Scope:** the module or model package name as it is on disk: `glm53_flash`, `glm53`, `deepseek_v41`, `dsv4`, `minimax_m31`, `qwen38_flash_next`, `common`, `mono`. Letters, digits and `._/-`, no space before the colon.
- **Title:** sentence case, imperative, plain words, no trailing period. One space between fields and after the colon.
- **At most 12 words**, not counting the `[...]` tags; `glm53_flash:` is one word. Drop file and kernel names; the body says them.
- The title becomes the squash commit on `main`, so it must read as a commit subject.

| Fails or too long | Passes |
| --- | --- |
| `[Feat][MI355X] glm53_flash: ...` (no space between tags) | `[Feat] [MI355X] glm53_flash: Serve MTP verify steps on the monokernel` (8) |
| `[Perf] [mi355x] glm53: ...` (lowercase hardware) | `[Perf] [MI355X] glm53: Score the paged indexer keys per wave` (8) |
| `[Fix] GLM-5.3 Flash: ...` (space in scope) | `[Fix] glm53_flash: Check the index cache by its dequantized keys` (9) |

## Opening the PR

There is no push access to `sgl-project/sgl-amd-mono`; PRs come from forks (`MarloweAI:perf/...`, `jhinpan:glm53-fp8-kv`). Use the gh wrapper without the tokens in the environment:

```bash
GH="env -u GH_TOKEN -u GITHUB_TOKEN /home/jacchang/bin/gh"
$GH repo fork sgl-project/sgl-amd-mono --remote --remote-name fork --clone=false
cd ~/PR/sgl-amd-mono
git fetch origin main && git switch -c jacob/<topic> origin/main   # or rebase the work branch
```

Lint before committing. `pre-commit` is not installed on the login node and `python3 -m venv` fails there, but the hooks' exact versions (isort 7.0.0, ruff 0.15.1, codespell 2.4.1) are in `/shared_nfs/jacchang/fmtpkgs`:

```bash
export PYTHONPATH=/shared_nfs/jacchang/fmtpkgs; B=/shared_nfs/jacchang/fmtpkgs/bin
F=$(git diff --name-only origin/main)
python3 -m isort --check-only $F
$B/ruff check --select=F401,F821,F823,UP037 $F && $B/ruff format $F
python3 -m codespell_lib --config .codespellrc $F
```

The `no-commit-to-branch` hook refuses commits on `main`; work on a branch. Commit with the identity passed per command, push to the fork, open as draft:

```bash
git -c user.name="Jacob0226" -c user.email="jacchang@amd.com" commit -F /tmp/msg.txt
git push fork jacob/<topic>
$GH pr create --repo sgl-project/sgl-amd-mono --draft --base main \
    --head Jacob0226:jacob/<topic> --title "[Feat] [MI355X] <scope>: ..." --body-file /tmp/body.md
```

Mark the PR ready (`$GH pr ready <N> -R sgl-project/sgl-amd-mono`) before asking the model's code owner from `.github/CODEOWNERS` to review (glm53 and glm53_flash: `@jhinpan`): a draft reads as not done (#268: "I thought it's a draft PR"). Merge is "Squash and merge", after CI is green (#188's approval waited for it).

CI (`scripts/ci/README.md`):

| Check | Say |
| --- | --- |
| GitHub-hosted | `lint` (pre-commit on all files), `Check PR title`, and `static-checks` (`test/unit` against the newest ROCm image's SGLang) |
| `AMD PR test` | GPU tests on CI nodes, after a maintainer adds `run-ci` (`run-ci-extra` adds GPQA, for attention, KV cache or long-sequence changes). The code owner approves only once it has run at the head (#141) |
| Base-branch scripts | The CI's scripts and `scripts/ci/models.py` come from the base branch, so a new kernel test file or model entry runs only after merge. Give its results by hand and say so (#186: the code owner ran the new kernel test himself) |
| Speed gate | Median TPOT more than 5% worse than the base at a covered concurrency fails. When the gate serves a config the change does not touch (#141: `ARGS` keeps the f32 state), say so and that its `Speed gain` row will not move; add the `models.py` entry that gates the new path as a follow-up |
| Coverage widens | Add the new widths to the model's `gate_concurrency` and microbench rows in `scripts/ci/models.py`, and a recipe for a new TP or checkpoint (#129, #133; #123 asked for the entry in the PR itself) |
| CI cannot serve it | A checkpoint not staged on the CI nodes makes its e2e test only warn: say so, and that your results are the only evidence (#123, #311) |
| Red check | Give each failure's root cause: one also red on `main` or on other PRs from the same image date is not this PR's. The code owner merged #177 with a red `AMD PR test` only after each failure was shown red on `main` with its fix PR linked |

## Reviewing a PR

Use this for your own branch before marking it ready, and for someone else's PR. Draft the review locally; post nothing to GitHub until the user approves the text.

**1. Get the facts.** Fetch the head (`git fetch origin pull/<N>/head:pr-<N>`), the body, the diff against its real base (`main`, or the parent PR's head when stacked), and the CI checks. Read `.github/CODEOWNERS` for who owns each touched path.

**2. Check the body against the diff.** Each claim in Motivation and Modifications holds in the code; every new SGLang read is in `SGLANG_READS`; no commits from another PR are carried; the title passes the format below.

**3. Walk the checklist.** Each row links to the section with the detail.

| Area | Ask |
| --- | --- |
| Scope | One change? An independent fix in its own `[Fix]` PR? Only what the server builds: no dev toggles, dead branches, unproven mechanisms ([Rules](#rules)) |
| Configs | Every config the spec now accepts has results, a refusal, or a Not covered line; untouched builds keep their ISA ([Modifications](#modifications)) |
| Fail-stop | Every new launch's waits inside the guard, with a fault-injection e2e case at a site a served step reaches |
| SGLang contract | Declared reads read directly, SGLang behaviours the kernel relies on checked, features that read the outputs handled or refused, values at their limits refused at startup |
| Tests | Each test fails when its path breaks; none of the defects in the "Tests that pass when they should fail" table; the kernel tests reach every new width and TP |
| Accuracy | On vs off on one stack at the head; the load reaches the kernel (share of steps); GSM8K paired (McNemar); RULER2 at 640K for long-context models; real acceptance ([Accuracy Tests](#accuracy-tests)) |
| Speed | Same-configuration A/B with rounds or swap stated; a control past the largest width; the covered widths; arithmetic from launch µs to step; slower cells stated ([Speed Tests](#speed-tests-and-profiling)) |
| Toolchain | APIs exist in the image's FlyDSL / AITER; a clean rebase still uses `main`'s APIs; the branch is merged with current `main` |
| CI | Lint green at the head; each red check root-caused; `models.py` gates the new path; a test that only warns is said in the body |
| Docs | Package README rows, Requirements, CODEOWNERS for a new model |

**4. Reproduce what you can.** Rerun the cheapest checks that test a claim: `test/unit` on CPU, one kernel test, a CPU stand-in for a crash, a formula replayed by hand (#268's work split). Run a negative control: break the selection or the value and see a test fail. Say what you ran and what you did not.

**5. Write it the way the code owner does.**

```markdown
I reviewed <head sha> against <base> on <GPU, image tag, SGLang commit>.

**Verified**
- <claim>: <what you ran, the result>

**Requested changes**
1. **Blocking.** <what is wrong, with the evidence: file:line, a number, a failing command>. <the fix>.
2. **Not blocking.** <...>. A follow-up PR is fine.

**Suggested path** (only when the PR should be split or reordered)
- <...>

**Not verified**
- <what you did not run, so the author knows it is still on them>
```

Each item says what is wrong, the evidence, and the fix, in plain words; quote a permalink with a line range for code. Blocking means a wrong value, a missing fail-stop, an accepted config with no evidence, a body claim the code contradicts, or a test that cannot fail. Approve only when every Blocking item is answered and CI has run at the head; name the merge order when other PRs touch the same files.

## Tests

| Directory | Runs on | Command |
| --- | --- | --- |
| `test/unit` | CPU, needs SGLang importable | `python -m pytest -q test/unit` |
| `test/kernels` | 8 × gfx950 (skips otherwise) | `python -m pytest -q test/kernels/test_<model>_kernels.py` |
| `test/e2e` | a TP server on the node | `python -m pytest -q test/e2e/test_<model>_server.py` |

Run GPU tests with `ulimit -c 0` and `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1`; a faulting test otherwise writes a GPU core dump of tens of GB into the working directory. Give each FlyDSL experiment a fresh, existing `FLYDSL_RUNTIME_CACHE_DIR` (`mkdir -p` it first): the cache key ignores env vars read at trace time, and a missing directory silently falls back to `~/.flydsl/cache`.
