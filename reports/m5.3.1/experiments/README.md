# M5.3.1 reproduction

Use the pinned LLVM and CUTLASS submodules and one isolated virtual environment
per checkout. Install the native Jacquard package in each with scripts/build.sh.
R53 is 4b6cd998b714e8811beabb1af2ebc9f89146fbad. Run A2 commands at the root
of the A2 checkout. Use Bash, Python 3.10 or newer and NumPy for verification.
GPU collection additionally needs CUDA, the SM90 build, the test dependencies
and the existing SGLang interpreter and tuning files.

## Offline

Run the following commands from the checkout. The self-test invokes fresh
optimized Python processes against temporary, individually resealed fixtures.
No old reducer runs. A zero exit from self-test certifies the checker examples
only. A missing suite makes the release check fail.

```sh
exp=reports/m5.3.1/experiments
bash "$exp/verify.sh" --self-test
bash "$exp/verify.sh" --gate G0 --results reports/m5.3.1/results
bash "$exp/verify.sh"
```

## Collection

Select one idle device. Set LAB to a new absolute scratch directory outside
the repository. Use independent data directories with room for at least two
rotating weight sets per workload, compiler caches and output. One W1 natural
B=1 pilot takes about 3.4 GiB for its three layers. Use a few minutes for the
pilot and set JQ_SUITE_TIMEOUT for longer jobs. Its default is 24h per suite.
Do not overlap jobs on one UUID.

```sh
export CUDA_VISIBLE_DEVICES=0
export R53_PYTHON=/scratch/r53-env/bin/python
export SGLANG_PYTHON=/workspace/llm-stack/envs/sglang/bin/python
export LAB=/scratch/jacquard-a2
mkdir "$LAB"
exp=reports/m5.3.1/experiments
bash "$exp/run.sh" --suite smoke --seed 919 --out "$LAB/pilot" --pilot
bash "$exp/run.sh" --suite smoke --seed 919 --out "$LAB/smoke"
bash "$exp/run.sh" --suite mechanisms --seed 919 --out "$LAB/mechanisms"
bash "$exp/run.sh" --suite regression --seed 7301 --out "$LAB/regression"
bash "$exp/run.sh" --suite holdout --seed "$FRESH_SEED" --out "$LAB/holdout"
bash "$exp/archive.sh" --lab "$LAB" --out "$LAB/results"
```

The pilot runs one point and cannot enter a formal archive. Each point records
admission and timing separately, linked by content, native revision, GPU UUID,
actual override and resolved artifact. In each diagnostic graph, every layer is
cloned on each of two passes. Two replays are followed by two ordinary replays
with one final result and a third ordinary replay after negating X. Timing has
no extra clones. Failed graph capture is an error for recorded experiments.
Event arrays are in replay order. Multiply milliseconds by 1000 and divide
by the graph call count. ABBA is repeated once for a drift above 3 percent.
The clock readings bracket each direction.

Point files are written once. Archive creation refuses an existing destination.
Each suite contains point-NNNN.json.gz, summary.csv and sha256.json. Summary rows
are checked against both raw directions and every attempt. File hashes detect
accidental changes. The extrema witnesses check numerical summaries against
the independently evaluated outputs. They cannot authenticate a coordinated
rewrite of the raw evidence. A local capture is required to repeat the full
elementwise comparison.

At WP1, collection supports the release triplet, selection and migration.
The diagnostic F0 driver, the full admitted peer set, the four remaining
evidence families and the final acceptance rules are still open. The two
mechanism suites report missing construction explicitly. The default gate stays
closed. Do not run holdout until the selection and freeze are complete.

For the R53 historical slot probe, run the baseline driver by absolute path
from a clean R53 checkout and its native interpreter with OUT set to a fresh
directory. It records snapshots and slot observations for W1 and W5.

## Typed access

On an idle GPU with a fresh native build, use the following command.
The driver builds four defaults and three complete suffixes per entry.
Its output needs about 60 MiB plus compiler caches. The snapshots, compiled
kernels, manifests, hashes and per-call compressed evidence stay under OUT.

```sh
OUT="$LAB/views" bash reports/m5.3.1/experiments/typed/run.sh
```

cut1 reads the entire routed K domain. cut2 divides it into two equal
page intervals. shifted moves the routed hidden activation by 64 elements
at both ends of the same cut2 relation. The external replay uses the actual
IDs and probabilities observed at the internal entry. The duplicates cases
exercise nonuniform weights and a hole. The test reads a diagnostic invocation's
workspace after synchronization and checks the grouped record, full BF16 H row,
prefix and suffix guards, descriptor offset, consumer intervals and complete output.

## Worker claims and views

`bash reports/m5.3.1/experiments/verify.sh --views` reopens the 18 archived
device logs, validates publication identity, checks the archived IR, the
emitted configuration and the actual grouped row addresses. This command
uses Python and NumPy only. It grants no gate by itself.

`OUT="$LAB/claims" bash reports/m5.3.1/experiments/workers/run.sh`
requires the installed native package on one idle SM90 GPU. Allow about
100 MiB for the two three-group defaults, ten traced suffixes, logs and
one failing permission edit per entry. The driver compiles before the
six-minute execution watchdog. In each record, trace fields are listed
in order. Kinds 18, 6 and 19 join claim, complete and rejoin by CTA, warp
and per-shard order. The first record contains the effective permission
bits in the variant column. A loan has one elector. Check the schedule,
actual group bits and these events together.

## Service and contract checks

Run `OUT="$LAB/contracts" bash reports/m5.3.1/experiments/contracts/run.sh`
on one idle GPU. The driver uses the installed compiler to export ten
default programs and then replays four complete suffixes from each.
It checks all named interventions against the historical inventory and
performs CPU and device tests for service changes. Allow 1 GiB of scratch
space and memory for the largest W2 weights. The C1 controlled grid and
C3 service perturbation are generated fixtures. The C2 inputs come from
the installed calibration. The C1 pair uses identical generated templates
and a common cubin. The script checks this before linking the file.

Copy the four compressed records from the contracts output to a new
results/contracts folder. Copy the W1 and W5 compressed records from
the worker experiment under results/workers/W1 and results/workers/W5.
Run `bash reports/m5.3.1/experiments/verify.sh --protocols "$CODE_SHA" --results "$RESULTS"`.
This command checks the exact probe domain, reported outcomes, price
tables and physical claim records. It does not issue G0 or G1.
