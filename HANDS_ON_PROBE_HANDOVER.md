# Hands-on handover for audio answer selection

## Instructions for ChatGPT

I am rebuilding the selection probes myself. Teach me and give me Python I can paste into files I create. I will run the commands, inspect the outputs, and decide when to move on. Assume this is a fresh chat with no workspace access or memory of earlier conversations.

- Work on **one small executable step at a time**. Give the filename, complete runnable code for that step, one terminal command, and the checks I should read in the output. Once I have a file, show a small edit or complete replacement function when that is easier to apply.
- Explain what each array means, its shape, where the labels enter, and which split supplies each statistic. Walk through one actual row I paste back when I am confused.
- I want to type or paste the code, run each step in the foreground, and paste back outputs or errors. Give me a chance to predict or explain what should happen before revealing the answer when I ask to learn a concept. When I ask directly for the code, give it to me.
- Use plain Python, NumPy and scikit-learn for the first probes. Add pandas, PyArrow or openpyxl when a file format warrants it. Prefer a few functions I can read independently. Keep file paths explicit and let me supply them on the command line.
- Keep training, validation, freezing, testing and reporting as commands I trigger separately. An ordinary loop over recordings or a small validation grid is fine. Skip orchestration layers, background jobs, remote execution, auto-resume, and pipelines that train and test in one command unless I ask for them.
- Treat historical inputs and saved runs as read-only. Put my code and artifacts in a new directory I choose. Use a fresh output directory for each fit or deliberate rerun.
- Default to **CPU only** for saved features and linear probes. The account must never use more than **three GPU cards total**, including concurrent jobs. If we ever need to regenerate outputs, plan that separately with me. The first exercise uses no GPUs.

## The problem

A recording arrives from a task that the **selector** has never fitted on. Several fixed Qwen2-Audio checkpoint and prompt combinations already produced answers for that recording. The selector returns **one of those answers**. We want a rule that chooses the right candidate for this recording and transfers across tasks.

The answering model still gets the task prompt and its label scheme. Original uses ordinary labels, symbolic maps them to symbols, and flipped permutes the label names. The saved decoded answers are in the task's common label space. The selector can use the current recording's candidate outputs, hidden states, token probabilities, validity, and known candidate identities. It predicts using one recording at a time. Reference labels are available for training and evaluation only. Exclude task ID as a feature and avoid target-task statistics, batches, or history in the selector. The intended workflow selects after generation, so it assumes the candidate outputs already exist.

There are seven distinct selection settings. Each fit belongs to one row of this table. The order is the historical tie-break order. The checkpoint names are `it`, `symbol`, `dg_sym` and `dg_flip`. In particular, the checkpoint named `symbol` and the prompt named `symbolic` are different.

| Setting | Fixed | Candidate order |
| --- | --- | --- |
| `modes-it` | IT checkpoint | original, symbolic, flipped |
| `modes-symbol` | Symbol checkpoint | symbolic, original, flipped |
| `modes-dg_sym` | DG-Sym checkpoint | symbolic, original, flipped |
| `modes-dg_flip` | DG-Flip checkpoint | flipped, original, symbolic |
| `checkpoints-original` | Original prompt | it, symbol, dg_sym, dg_flip |
| `checkpoints-symbolic` | Symbolic prompt | dg_sym, it, symbol, dg_flip |
| `checkpoints-flipped` | Flipped prompt | dg_flip, it, symbol, dg_sym |

Start with `modes-it`. Expand to the other settings after I can trace one full decision. We do not select among all twelve checkpoint and prompt combinations at once.

## Data and splits

These counts refer to distinct recordings before a method-specific filter. Every candidate for a recording stays in the same split.

| Dataset | Probe fit | Ordinary validation | Separate seen-task test |
| --- | ---: | ---: | ---: |
| SLUE Phase 2 HVB, multi-label dialogue acts | 799 | 201 | 500 |
| CREMA-D, speech emotion | 573 | 164 | 500 |
| English MInDS-14, banking intent | 0 | 200 | — |

HVB and CREMA-D use their **dataset validation splits** for the saved `probe_train` pools. Within those pools, the probe split holds out whole HVB issues or conversations (`issue_id`) and whole CREMA-D actors (`actor_id`) for ordinary validation. All 200 English MInDS-14 `probe_val` rows are for probe validation. The original Qwen2-Audio adapters used all three datasets' original **training splits** for their own training.

The six historical unseen evaluation tasks are Skit-S2I (500), RAVDESS-Song (132 distinct recordings), MInDS-14 French (106), MInDS-14 Korean (119), MELD emotion (500) and VoxCeleb (500). Their saved training pools are outside this experiment. These six tasks have already informed past rounds, so use them for comparison with prior work and describe them as exploratory evidence of transfer.

For a comparable run, recover exact recording membership before fitting. Use the saved split if available. The frozen ordinary `validation/predictions.csv` from Round 6 can also recover it. Deduplicate the validation identities across candidates by task, pool and row. Use the complement **within each of the original HVB and CREMA-D `probe_train` pools** for probe fit, after checking the pool and validation memberships. English has no fit complement. Recovering historical membership this way does not recover group IDs. Obtain the original group IDs or a verified group map for any new grouped split or cross-fitting. A row number cannot stand in for a group.

## Saved data format

On the original machine the feature root was `/home/rohita/minimal_probe_selection/out/qwen`. Treat this as a reference path. Ask me for the actual root or for an example directory listing if I am on a different machine.

```text
<feature_root>/<checkpoint>/<mode>/<task>/<pool>/
    answers.csv
    states.npy
    meta.json
```

- `answers.csv` has one row per recording. Useful columns include `split`, `row`, `prediction` (the decoded answer), `truth`, `valid`, `correct`, and `logprob_mean`. Verify the CSV columns in my copy. Parse boolean values explicitly. An invalid output counts as wrong, and a valid output can still be wrong.
- `states.npy` has shape **[saved layers, CSV rows, 4096]** in the original files. Use `meta.json` to map the layer number to its array axis. Historical layers were 4, 8, 12, 16, 20, 24, 28 and 32. The extraction pass saved the decoder state at the last answer token before EOS, with a fallback for empty answers. Load with memory mapping and read one layer at a time.
- The index into the recording axis is the **CSV position**, while `row` is an identity from the dataset. Match recordings across candidate files by task, split or pool, and row. Check that these identities and reference labels agree across candidates before treating the arrays as aligned. Preserve CSV order when looking up vectors.
- `logprob_mean` is the mean log probability of generated tokens. Its exponential is the geometric mean token probability. Check finiteness for valid rows before using it.

A useful representation after alignment is `hidden[N, K, 4096]` and `valid[N, K]` for `N` recordings and `K` candidates. Keep `correct[N, K]` and the decoded predictions alongside them for fitting and grading. For a shared correctness probe, flatten the valid training answers into individual rows. For a joint selector, keep the candidate axis together. For a switching rule, form pairs from the same recording.

## How I want to build it

1. **Inspect and align one setting.** Start with the three prompt candidates for IT and one training-source pool. Print one joined recording showing its ID, CSV positions, decoded outputs, validity, correctness, mean token log probabilities and each vector's shape. Ask me to check it before moving on.
2. **Write the four baselines manually.** Start from a toy array with three candidates. Have me predict the expected answers for an invalid output, a two-way vote tie, and a case where all candidates are wrong. Then run the same functions on a held-out validation split. Baselines and the probe must grade the same recordings.
3. **Build a shared hidden-state probe.** Use one fixed layer at first, such as layer 32 for the IT setting. Fit a standardizer and one binary logistic regression on valid answer vectors from HVB and CREMA-D fit rows, with label 1 if that answer is correct. The same weights score all three prompts. On validation, apply the training scaler, score each candidate and pick the highest score among valid answers. Show one prediction from the dot product through the chosen slot.
4. **Rebuild E07 if I want the reference next.** Add its confidence branch as a separate fit. Check the two logits separately before blending them. Reproducing the exact historical E07 additionally requires its saved layer, regularization and preprocessing or the original validation search. Label a simplified recreation accordingly.
5. **Try one new idea at a time.** Write a short hypothesis, the one change being tested, and which result would count as success. Keep the recording split, candidate order and baselines fixed. Ask me before adding further experiments.
6. **Have me freeze, test and report manually.** After I choose settings on validation, save the fit, preprocessing, candidate order, layer, hyperparameters and the split IDs or a split reference. Record the chosen files in a small manifest or run note. I will launch evaluation against those saved artifacts and then export the task-wise comparisons. Test labels supply the grades and hindsight baselines after the choices are made.

## Baselines and reporting

- **Source best** is the single candidate with the highest accuracy over the entire task in the current candidate set. Fix it for every recording in that task. It can differ across tasks. Count an invalid answer from that candidate as wrong. A **training default** comes from the training split and is a different quantity.
- **Majority vote** counts matching **decoded labels** among valid answers. Resolve tied labels using the earliest candidate in the stored order among those tied labels. An all-invalid recording scores zero.
- **Random** is the expected accuracy of uniform choice across all candidate slots. Per recording this is the number of correct slots divided by `K`, with invalid slots scoring zero.
- **Ideal oracle** scores one whenever any candidate is correct, and zero otherwise.

At first, print a per-recording table showing candidate scores, chosen candidate, decoded answer and correct/incorrect outcome. For the final report, keep a single readable CSV or worksheet with one row per experiment, task and candidate set and a clear mode/checkpoint selection column. Include (N), the source-best candidate, the probe accuracy, the four baseline accuracies and the four differences in **percentage points**. Keep mode tables grouped by checkpoint and checkpoint tables grouped by prompt. Export numerical values that are directly readable. Compare performance task by task.

For source best, also record **rescues** where the probe is right and the fixed candidate is wrong, and **losses** for the reverse. The delta is `100 × (rescues − losses) / N`. A zero can mean the same choices, different choices with the same grades, or equal numbers of rescues and losses.

## Historical methods for context

These are references I can choose to rebuild. Begin with the data inspection before implementing any of them.

| Reference | What it does |
| --- | --- |
| E07 | Scores each valid answer separately. A shared logistic regression reads its last-answer-token hidden state and returns `H`. A second reads token confidence with candidate-specific intercepts and slopes and returns `Q`. Pick the largest `0.75 * H + 0.25 * Q`. For the confidence fit, let `q` be the log odds of the geometric mean token probability with numerical clipping. Let `d = one_hot(candidate) - 1/K`. Standardize the columns of `[q, d, d * (q - mean_q)]` using training statistics. |
| E44 | Takes one input per recording, concatenates the standardized candidate vectors from a common layer and produces `K` logits. Apply softmax over valid slots and minimize `-log(sum of probabilities on the correct valid slots)`. Fit only on recordings with at least one correct and one wrong valid answer. |
| E45 | Uses the same joint input and mask as E44. Trains with cross-entropy against equal mass on each correct valid candidate. |
| E46 | Uses E44's loss. Subtracts the current recording's mean valid-candidate vector from each valid vector before standardization and concatenation. |
| E50 | Subtracts a fraction of each candidate's equal-source mean E07 logit from its current logit. All seven settings chose zero subtraction on validation, reproducing E07. |
| E51 | Starts with the best equal-source training candidate. Fits two logistic regressions per set on [default E07 probability, challenger E07 probability] for valid pairs. A rescue is wrong to right, a loss is right to wrong, and the other cases are negative for both models. Generate training pair scores and fold defaults out of fold by conversation or actor. At inference, use the full training fit and default. Switch only when the best predicted rescue probability minus loss probability is positive. |
| E52 | Keeps E51's default and switch training labels. Uses the two candidates' geometric mean token probabilities as inputs to fresh rescue and loss regressions. |

The joint selectors E44–E46 chose original every time it was valid with IT fixed in the historical unseen evaluation. For a new selector, check how often it changes its pick and whether those changes rescue more answers than they lose.

## Start the new chat here

After reading this file, give me **one first exercise**. Help me write `inspect_recording.py` for **one IT recording from the saved HVB `probe_train` pool**. It should take my feature root and an optional row ID, read the three candidate files, align the recording, and show the inputs described in step 1. Include one foreground command with a path I can replace and tell me what I should check in the output. Wait for my output before moving on to the baselines or fitting. If the files on my machine differ from the layout above, ask me for the smallest listing or header that resolves the difference.
