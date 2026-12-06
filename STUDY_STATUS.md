# Study status: CURL reproduction and robustness extension

Written by `run_part.py`; do not edit by hand. Each pod rewrites only its own block below (between its BEGIN and END lines): at every experiment start and end, and every 10 minutes while one runs. A copy of each block also syncs to your computer (`sync/pod<k>/status/`). Combine them with `py run_part.py --merge_status sync`, or git-merge the pods' copies of this file: the blocks never touch, so the merge has no conflicts.

**Plan (proposal v2).** 30 experiments: 3 DMControl tasks (cartpole swingup, finger spin, walker walk) × 2 agents (CURL; the matched ablation without the contrastive loss) × seeds 1–5. Each trains for 500k environment steps with 51 clean evaluations of 10 episodes, then runs the robustness sweep (clean + 14 corruptions, episode seeds 10001–10010) on its final checkpoint.

- **Milestone phase** (progress presentation): CURL on all three tasks (the reproduction) and the Cartpole ablation (the first extension result, 5 paired seeds).
- **Rest phase** (final report): the Finger and Walker ablation.
- 5 pods, one part each, CURL runs first. Longest part: est. 14.2 h for the milestone phase, 23.3 h for everything (estimates derived from the pilot timings).

<!-- BEGIN part 1 of 5: written only by pod 1 -->
### Pod 1 (part 1 of 5): not started

No update from pod 1 yet.

| # | phase | experiment | seed | state | done | evals | last eval | sweep | train h |
|---|---|---|---|---|---|---|---|---|---|
| 1 | milestone | cartpole curl | 1 | not started | - | - | - | - | - |
| 2 | milestone | finger curl | 1 | not started | - | - | - | - | - |
| 3 | milestone | walker curl | 1 | not started | - | - | - | - | - |
| 4 | milestone | cartpole ablation | 1 | not started | - | - | - | - | - |
| 5 | rest | finger ablation | 1 | not started | - | - | - | - | - |
| 6 | rest | walker ablation | 1 | not started | - | - | - | - | - |
<!-- END part 1 of 5 -->

<!-- BEGIN part 2 of 5: written only by pod 2 -->
### Pod 2 (part 2 of 5): not started

No update from pod 2 yet.

| # | phase | experiment | seed | state | done | evals | last eval | sweep | train h |
|---|---|---|---|---|---|---|---|---|---|
| 1 | milestone | cartpole curl | 2 | not started | - | - | - | - | - |
| 2 | milestone | finger curl | 2 | not started | - | - | - | - | - |
| 3 | milestone | walker curl | 2 | not started | - | - | - | - | - |
| 4 | milestone | cartpole ablation | 2 | not started | - | - | - | - | - |
| 5 | rest | finger ablation | 2 | not started | - | - | - | - | - |
| 6 | rest | walker ablation | 2 | not started | - | - | - | - | - |
<!-- END part 2 of 5 -->

<!-- BEGIN part 3 of 5: written only by pod 3 -->
### Pod 3 (part 3 of 5): not started

No update from pod 3 yet.

| # | phase | experiment | seed | state | done | evals | last eval | sweep | train h |
|---|---|---|---|---|---|---|---|---|---|
| 1 | milestone | cartpole curl | 3 | not started | - | - | - | - | - |
| 2 | milestone | finger curl | 3 | not started | - | - | - | - | - |
| 3 | milestone | walker curl | 3 | not started | - | - | - | - | - |
| 4 | milestone | cartpole ablation | 3 | not started | - | - | - | - | - |
| 5 | rest | finger ablation | 3 | not started | - | - | - | - | - |
| 6 | rest | walker ablation | 3 | not started | - | - | - | - | - |
<!-- END part 3 of 5 -->

<!-- BEGIN part 4 of 5: written only by pod 4 -->
### Pod 4 (part 4 of 5): not started

No update from pod 4 yet.

| # | phase | experiment | seed | state | done | evals | last eval | sweep | train h |
|---|---|---|---|---|---|---|---|---|---|
| 1 | milestone | cartpole curl | 4 | not started | - | - | - | - | - |
| 2 | milestone | finger curl | 4 | not started | - | - | - | - | - |
| 3 | milestone | walker curl | 4 | not started | - | - | - | - | - |
| 4 | milestone | cartpole ablation | 4 | not started | - | - | - | - | - |
| 5 | rest | finger ablation | 4 | not started | - | - | - | - | - |
| 6 | rest | walker ablation | 4 | not started | - | - | - | - | - |
<!-- END part 4 of 5 -->

<!-- BEGIN part 5 of 5: written only by pod 5 -->
### Pod 5 (part 5 of 5): not started

No update from pod 5 yet.

| # | phase | experiment | seed | state | done | evals | last eval | sweep | train h |
|---|---|---|---|---|---|---|---|---|---|
| 1 | milestone | cartpole curl | 5 | not started | - | - | - | - | - |
| 2 | milestone | finger curl | 5 | not started | - | - | - | - | - |
| 3 | milestone | walker curl | 5 | not started | - | - | - | - | - |
| 4 | milestone | cartpole ablation | 5 | not started | - | - | - | - | - |
| 5 | rest | finger ablation | 5 | not started | - | - | - | - | - |
| 6 | rest | walker ablation | 5 | not started | - | - | - | - | - |
<!-- END part 5 of 5 -->
