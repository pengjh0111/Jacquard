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

## Earlier observations

The superseded peer, regression, retry, layout and projection packets are
in the immutable Git tree 907f334. Earlier smoke, price and physical
observations are pinned to c269e11. The 919 action slice, the
W4 and W5 single-row packets and the dcaf0d5 limits and admission
catalog are also available from the verified d5522b0 tree. Restore these and the earlier
per-model mechanism slices and 91908a8 controls outside the checkout. The current aggregate
contains the same 8f61210 mechanism and stream records. The archive
reader and self-test use only local files. This command is only for
reproducing earlier report sections.

```bash
old=$(mktemp -d)
python - "$old" <<'PY'
import hashlib, json, pathlib, subprocess, sys
root = pathlib.Path("reports/m5.3.1/results")
anchors = {
    "earlier-attribution.json": "907f33465945d9297b14f2f1ef8c19896b0780de",
    "earlier-windows.json": "d5522b0bbb42a5702d3c49e5dd475d547f2b8181",
    "earlier-calls.json": "c269e11cea11b5254473531e53e5694fe954c48d",
}
for index, anchor in anchors.items():
    doc = json.loads((root / index).read_bytes())
    if doc["dirty"] or doc["commit"] != anchor:
        raise SystemExit("invalid history anchor")
    files = doc["files"]
    raw = subprocess.check_output(["git", "archive", anchor, *files])
    subprocess.run(["tar", "-xf", "-", "-C", sys.argv[1]], input=raw, check=True)
    for name, digest in files.items():
        if hashlib.sha256((pathlib.Path(sys.argv[1]) / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(name)
PY
previous="$old/reports/m5.3.1/results"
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
export VLLM_PYTHON=/workspace/llm-stack/envs/vllm/bin/python
export TRTLLM_PYTHON=/workspace/llm-stack/envs/trtllm/bin/python
export DEEPGEMM_PYTHON="$SGLANG_PYTHON"
export LAB=/scratch/jacquard-a2
mkdir "$LAB"
exp=reports/m5.3.1/experiments
bash "$exp/run.sh" --suite smoke --seed 919 --out "$LAB/pilot" --pilot
bash "$exp/run.sh" --suite smoke --seed 919 --out "$LAB/smoke"
bash "$exp/run.sh" --suite mechanisms --seed 919 --out "$LAB/mechanisms"
bash "$exp/peers/qualify.sh"
bash "$exp/run.sh" --suite regression --seed 7301 --out "$LAB/regression"
# Only after final selection and registration of a previously unused seed
python -O "$exp/freeze.py" --lab "$LAB" --seed "$FRESH_SEED"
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
Each suite contains points-NNNN.jsonl.xz, summary.csv and sha256.json. Summary rows
are checked against both raw directions and every attempt. File hashes detect
accidental changes. The extrema witnesses check numerical summaries against
the independently evaluated outputs. They cannot authenticate a coordinated
rewrite of the raw evidence. A local capture is required to repeat the full
elementwise comparison.

For separate idle devices, pass --workload W1 and --out "$LAB/smoke/shard-W1"
after creating the smoke directory. Use disjoint W4 and W5 shards to finish smoke.
Use one common parent and one UUID per key. The archiver accepts either these shards
or one complete suite, verifies their union and rejects missing and duplicate keys.
Pilot runs accept --pilot-index to check one noninitial case. Archive creation
also consumes the raw views, contracts, claims and shared directories described
below. Each isolated run must use the same measured code version. A pilot or an
unresolved failed point blocks formal archival. Leave holdout unused until the
default selection, full peer set and freeze are ready.

Construction runs jq-f0 and jq-f1. Selection measures jq-f1 again with jq-f2.
Smoke also repeats both comparisons with a common 200-register diagnostic ceiling.
The generated entry uses the same ordinary work loop. Its benchmark header
writes the description only in the capture variant. Capture and upload happen
before timing. For weights over 8 MiB the sha256 field covers the concatenated
binary SHA-256 digests of consecutive 8 MiB chunks, including a short final
chunk. The chunk_bytes field identifies this encoding. All bytes are read
at each consumption. An unchunked digest covers the tensor bytes directly.

For the R53 historical slot probe, run the baseline driver by absolute path
from a clean R53 checkout and its native interpreter with OUT set to a fresh
directory. It records snapshots and slot observations for W1 and W5.

## Typed access

On an idle GPU with a fresh native build, use the following command.
The driver builds four defaults and five complete suffixes per entry.
Its output needs about 100 MiB plus compiler caches. The snapshots, compiled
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
The fourth variant, padded, keeps the shifted base and adds 64 BF16 elements
between rows. Check the trailing guard of every live physical row and join
each activation hash to its logical slot across all variants. Reordering
within an expert is permitted. The verifier requires one device and seed.

To archive a new run, create a fresh parent directory and use the code
revision recorded by the clean installation. The archive requires all
30 observations. The final variant, segmented, has the same pitch
and base as padded. The first 64 columns move to the end of the
row and the others move down by 64. The unused 128-byte guard is
between the two physical intervals. The --padded and unqualified
readers remain available for the 24 and 18 observation archives.

```sh
exp=reports/m5.3.1/experiments
mkdir "$LAB/typed-index"
python "$exp/archive.py" --views-only "$(git rev-parse HEAD)" --lab "$LAB" --out "$LAB/typed-index/typed"
bash "$exp/verify.sh" --views --segmented --results "$LAB/typed-index"
```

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

## Shared placement

Run the following from the root of a clean measured checkout. The driver may
also be invoked by absolute path from a later report checkout. The measured
checkout supplies the installed package and bench modules. The stamp includes
a digest of the exact external driver. Each invocation needs about 2.2 GiB
of scratch for weights and input, plus probe caches, and an idle SM90 device.

```sh
OUT="$LAB/shared" bash "$exp/shared/run.sh"
bash "$exp/verify.sh" --shared "$(git rev-parse 1d1077e)"
```

The verifier reads results/shared by default. For an independent session, use
--results with a directory containing shared or call shared_check.shared with
the specific session directory and full SHA. Each row contains two directions
in ABBA order. The first image charges the routed proxy. The second uses the
production shared row. The last three columns of the per-key view give the
proxy and actual medians in microseconds and their ratio. A final drift flag
indicates a retained unstable key. The last summary columns count ratios above
1.03 and below 1/1.03. Repeating this experiment at the same seed checks run
sensitivity and does not increase the number of distinct workload keys.

## Frozen placement and feed

After the worker run, use the same checkout and the original claim artifacts.

```sh
CLAIMS="$LAB/claims" OUT="$LAB/fixed" bash "$exp/fixed/run.sh"
```

The two generated templates must match. This diagnostic uses the self
cubin and substitutes only the 256 feed words from the typed delegate
artifact. The production resolver still charges the real service.
Archive the two compressed records and both worker runtime binaries
per workload through archive.sh. The protocols check decodes the feed
vectors and joins each physical feed to the matching chain.

For the bounded smoke groups the effective diagnostic ceiling is the smaller
of 200 registers and the schedule's per-thread file limit rounded down to a
legal quantum. A 384-thread entry therefore uses 168 on the measured machine.
A failure to assemble or fit a cooperative grid terminates the run.

## Single-invocation and projection diagnostics

Use a clean native installation on one otherwise idle SM90 device. These
drivers need no peer packages. Reserve about 12 GB of scratch space per
timeline key, including the input tensors, and at least 2 GB of device
memory for timestamp buffers in addition to model state. Each timeline invocation
has a four-hour watchdog. Projection runs default to two hours. Set JQ_SUITE_TIMEOUT to change it.
Run indices 0 through 5 in smoke order, then 6 for W3 hot:8 at 1024.
Each output directory must be new. Use --pilot only in development.
A timeline directory contains all three methods and one NPZ per layer.
The offline command checks all records before emitting JSON. The order
digest compares local allocation tickets, leaving concurrent completion
and physical executor interleavings free. Use one fresh projection directory
per workload. Each of the 12 row files contains four widths and all forward
and reverse rounds. Physical FLOP and requested bytes are shape counts,
not hardware counters.

```sh
exp=reports/m5.3.1/experiments
export CUDA_VISIBLE_DEVICES=0
bash "$exp/timeline/run.sh" --index 0 --out "$LAB/clocks-0"
bash "$exp/verify.sh" --timeline "$LAB/clocks-0"
bash "$exp/levels/run.sh" --workload W1 --out "$LAB/levels-W1"
bash "$exp/verify.sh" --projections W1 --results "$LAB/levels-W1"
```

## Recheck the clean 91908a8 controls

Run the commands below in the report checkout with Python 3.10+ and
NumPy. The six-point set and repeats are distinct. The summary reader
never invokes a command that writes the submitted summary.

```sh
exp=reports/m5.3.1/experiments
r=${previous:?run Earlier observations first}
sha=$(git rev-parse 91908a8)
bash "$exp/verify.sh" --paired smoke --results "$r/smoke-91908a8" --summary "$r/paired-91908a8.json"
bash "$exp/verify.sh" --timeline "$r/timeline-91908a8"
for w in W1 W2 W3 W4 W5; do
  bash "$exp/verify.sh" --projections "$w" --results "$r/projections-91908a8/$w.jsonl.xz"
done
for n in 1 2; do
  bash "$exp/verify.sh" --shared-tail "$sha" --results "$exp/../results/price919-$n"
done
PYTHONPATH="$exp" python - "$r" <<'PY'
import sys
from archive import check_suite, Path
from matrix import SMOKE
root = Path(sys.argv[1])
for w, keys in (("W1", SMOKE[:3]), ("W5", SMOKE[5:])):
    print(check_suite(root / f"repeat-{w}-91908a8", "smoke", keys, 919))
PY
```

Use the collection environment above to reproduce each clean point. The
three smoke shards used --workload W1, W4 and W5 respectively. Set LAB
to a new directory. Repeat W1 with CUDA_VISIBLE_DEVICES=3 and W5 with
CUDA_VISIBLE_DEVICES=2, into "$LAB/repeat-W1" and "$LAB/repeat-W5".
Use the levels command once per workload and timeline command once per
index. W1 and W3 used device 3, W4 used 1, W5 used 2. Keep the JSON
from --timeline as "$LAB/timeline-$index.json". Write LAB under tmpfs
when scratch space allows. The seven full traces together with their
inputs require tens of GiB. The timeline directory in the repository
contains the smallest complete three-arm observation. A compressed
clock index contains measurements and digests. It cannot replace missing
per-event input to a formal gate.

Run the price probe from the unmodified clean measurement checkout.
These are the same four-word intervention and verification as the main
24-point sweep, selecting only B=1024 and changing the regression seed.
The command string records both changes. Each run needs fresh storage.

```sh
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/$exp/shared"
for n in 1 2; do
  out="$LAB/price-$n"
  XDG_CACHE_HOME="$out/cache" timeout 30m python -c 'import sweep; sweep.BATCH=(1024,); sweep.SEED=919; sweep.main()' "$out"
done
```

From the report checkout, pack fresh diagnostic files as follows.
Point archives use archive.pack_suite or archive.pack for explicitly
identified repeat subsets. CSV line endings are normalized to LF.
Raw point JSON and the lossless binary event values are unchanged.

```sh
python "$exp/diagnostics.py" --lab "$LAB" --out "$LAB/projections" --revision "$sha"
python "$exp/diagnostics.py" --lab "$LAB" --out "$LAB/trace" --revision "$sha" --timeline 0
python "$exp/clock_index.py" --lab "$LAB" --out "$LAB/clocks.json.xz" --revision "$sha"
bash "$exp/verify.sh" --clock-index "$sha" --results "$LAB/clocks.json.xz"
```

## Peer qualification and explicit tuning

Run one method on one idle UUID at a time, before any timed sweep.
For jq-default use the installed clean measurement Python. For jq-r53
set R53_PYTHON to the old native environment. For other backends see
qualification.BACKENDS for the required interpreter. The default method
also checks small and large ends of each production entry. Other methods
check B=8 and B=64 on both boundaries with one layer, two passes and
repeated Graph replay. A recorded exclusion is a completed probe.
Verification returns nonzero when any point is excluded. A successful
probe alone does not admit timing rows from a different version.
The separate node observer enumerates changes to the graph at each
ordinary call. Enumeration order alone does not measure GPU overlap.

```sh
export VLLM_PYTHON=/workspace/llm-stack/envs/vllm/bin/python
export TRTLLM_PYTHON=/workspace/llm-stack/envs/trtllm/bin/python
export CUDA_VISIBLE_DEVICES=0
m=sglang-triton
bash "$exp/peers/run.sh" --method "$m" --out "$LAB/qual-$m"
bash "$exp/verify.sh" --qualification "$m" --results "$LAB/qual-$m"
PYTHONPATH=bench "$SGLANG_PYTHON" -m compare.tune sglang --workload W1 --batches 30 31 46 47 --out "$LAB/sglang-extra"
PYTHONPATH=bench "$VLLM_PYTHON" -m compare.tune vllm --workload W1 --batches 30 31 46 47 --out "$LAB/vllm-extra"
```

The explicit tuning runs use the installed operators, the existing
override grid and uniform inputs at seed 42. Each accepted trial has ten
raw graph events after two warm-ups. This is a tuning measurement only.
Store the selected values in the existing config files before running
the mechanism suite. The suite has 71 original points followed by 26
external controls. A bridge reads X, IDs and weights from the actual
first layer of the first internal diagnostic replay. Its ABBA pairs
use a single external layer and are summarized separately. For a pilot
with both sides use --suite mechanisms --pilot --pilot-index 71.

## WP6 single-row projection

Run on an idle device with the installed compiler and library of the
same clean checkout. Allow up to four hours per full-layer shard,
including all assembly. Keep at least 20 GiB of free scratch per
workload and route. This diagnostic freezes the existing packed row8
services. No experiment changes the default deployment rule.

```sh
exp=reports/m5.3.1/experiments
for w in W1 W2 W3 W4 W5
do
  bash "$exp/levels/run.sh" --workload "$w" --dot --out "$LAB/dense-$w"
  bash "$exp/verify.sh" --projections "$w" --dot --results "$LAB/dense-$w"
done
for w in W1 W4 W5
do
  for route in natural mixed
  do
    dest="$LAB/$w-$route"
    bash "$exp/single_row/run.sh" --workload "$w" --route "$route" --out "$dest"
    bash "$exp/verify.sh" --single-row --results "$dest" >"$dest.json"
  done
done
```

The extra dense width ID 1 uses one live token in row8 storage.
Each dense row remains a separate task in this diagnostic. FP32 FMA
counts exclude the final shuffle tree and epilogue. The full call uses
one row only for eligible blocks. Direct, descriptor replay and queue
each withdraw both phases, isolate Up and Down, then combine both.
Masks 0, 1, 2 and 3 are measured forward and reverse in one process,
with a whole-arm retry on drift. Separate detailed runs observe tag 118
and frame identity. Only normal Graph samples enter the mask comparison.
The optional --pilot --arm jq-f1 run is for debugging and cannot pass
the complete verifier. The ordinary execution uses a single kernel.
A changed-input F0 replay first captures the matching alternate plan.

For bundled DeepGEMM set DEEPGEMM_PYTHON to the interpreter that
provides the extension. For a complete peer sweep capture all methods
individually. A new lab directory must be empty. Do not reuse the
admission data to infer output legality for a different workload.

```sh
export DEEPGEMM_PYTHON="$SGLANG_PYTHON"
exp=reports/m5.3.1/experiments
revision=$(git rev-parse b8cb45e)
dest=$previous/peers-b8cb45e
bash "$exp/verify.sh" --tuning "$revision" --results "$dest/search.json.xz"
bash "$exp/verify.sh" --qualification jq-default --results "$dest/jq-default.json.xz"
python "$exp/peer_archive.py" --revision "$revision" --lab "$LAB" --out "$LAB/search.json.xz"
python "$exp/peer_archive.py" --revision "$revision" --lab "$LAB" --method "$m" --out "$LAB/$m.json.xz"
```

Use the actual clean source revision for new collections. The two
packing commands above expect the corresponding original lab inputs
for that revision. The tuning verifier reconstructs the full candidate
product and takes the first minimum median among resource-legal rows.
It checks that the selected configurations are the ones the benchmark
will read. The tuning inputs match across backends. Their tuning GPUs
differ, so those absolute times are unsuitable for peer ratios.

The dense and full-engine bundles use the same verification code as
the live records. Keep the raw directories, and save each successful
single-row verification as "$dest.json" before packing. The packet
collector compares the compressed projection to the full timeline and
the saved result. Every hit is bound to a physical warp and ticket.
Full device timestamps remain in the regenerated lab.

```sh
revision=$(git rev-parse 26b0052)
python "$exp/diagnostics.py" --lab "$LAB" --revision "$revision" --dot --out "$LAB/dense-index"
python "$exp/diagnostics.py" --lab "$LAB" --revision "$revision" --single-row --out "$LAB/hit-index"
bash "$exp/verify.sh" --single-row --results "$LAB/hit-index/W1-natural.json.xz"
bash "$exp/verify.sh" --projections W1 --dot --results "$LAB/dense-index/W1.jsonl.xz"
```

Set revision to the checkout SHA for a new study. The archived versions
are in $previous/dense-26b0052, results/single-row-26b0052 for W1
and $previous/single-row-26b0052 for W4 and W5.

## Paired mechanism archive

In the clean measurement checkout at 5840d71, use the native and peer
interpreters above. Run the following for each W1 through W5 on its
own idle UUID, or sequentially. Keep the same shard for its bridges.

```sh
mkdir -p "$LAB/mechanisms"
w=W1
bash "$exp/run.sh" --suite mechanisms --seed 919 --workload "$w" --out "$LAB/mechanisms/shard-$w"
```

After all five shards, pack and verify. The reader reconstructs pair
statistics independently from the raw records. The last command can
also be used directly on the checked-in archive without any GPU.

```sh
PYTHONPATH="$exp" python -O -c 'from archive import pack_suite
from pathlib import Path
import sys
root = Path(sys.argv[1])
pack_suite(root / "mechanisms", root / "paired", "mechanisms", 919)' "$LAB"
bash "$exp/verify.sh" --paired mechanisms --results "$LAB/paired"
bash "$exp/verify.sh" --paired mechanisms --results "$previous/mechanisms-5840d71"
```

For the native rechecks run peers/run.sh and peer_archive.py separately
for deepgemm, flashinfer, trtllm-cutlass and trtllm-vanilla. The compressed
files under results/peers-5840d71 use --qualification with the same names.

## Direct retries

Use the same clean compiler, isolated cache and idle GPU as timeline.
One key needs a fresh external directory, up to 20 GiB of scratch and
a four-hour timeout. The seven keys have the timeline index order. Run
each in its own process. The pilot option cannot pass the formal reader.

```sh
for index in 0 1 2 3 4 5 6
do
  folder="$LAB/retry-$index"
  bash "$exp/retries/run.sh" --index "$index" --out "$folder"
  bash "$exp/verify.sh" --retries --results "$folder" > "$folder.json"
done
nvcc -arch=sm_90a -std=c++20 -lineinfo -O3 "$exp/retries/transfer.cu" -o "$LAB/transfer"
compute-sanitizer --tool racecheck --error-exitcode 1 "$LAB/transfer"
compute-sanitizer --tool racecheck --kernel-name kns=retry --error-exitcode 1 build/tests/lib/test_dispatch
compute-sanitizer --tool racecheck --error-exitcode 1 build/tests/lib/test_dispatch
```

Run each sanitizer probe independently and keep its exit code. The
cross-warp release/acquire control and the complete test_dispatch
racecheck are expected to require investigation on this toolchain.
For a pre-intervention timeline, run the following with the corresponding
uncompressed lab and no retention tag.

```sh
PYTHONPATH="$exp" python -O -c 'from pathlib import Path
from retries.check import inspect
import sys
for i in range(7):
    rows = inspect(Path(sys.argv[1]) / f"clocks-{i}/jq-f1", False)
    print(i, [sum(r[k] for r in rows) for k in ("attempts","retries","cross_warp","after_resource")])' "$LAB"
```

Pack each session independently. The retry archive retains the per-warp
event columns and the raw normal timing samples. The observed attempts
are ordered across warp streams within each CTA. Full clocks can be
regenerated with the same clean checkout.

```sh
revision=$(git rev-parse d6f8beb)
PYTHONPATH="$exp" python -O -m retries.index --lab "$LAB" --revision "$revision" --out "$LAB/retry.json.xz"
bash "$exp/verify.sh" --retry-index "$revision" --results "$LAB/retry.json.xz"
for session in a b
do
  bash "$exp/verify.sh" --retry-index "$revision" --results "$previous/retries-d6f8beb/$session.json.xz"
done
bash "$exp/verify.sh" --paired smoke --results "$exp/../results/smoke-5840d71"
bash "$exp/verify.sh" --clock-index "$(git rev-parse 5840d71)" --results "$exp/../results/clocks-5840d71.json.xz"
```

## Historical and action controls

Build R52 and R53 at the pinned revisions in separate worktrees with
their own interpreters. Use the installed A2 interpreter and a new
absolute lab for each session. Store R52_PYTHON and R53_PYTHON as
absolute paths to the native interpreters. The priority and history
suites need both. Selection and action comparisons need only A2.
Keep one UUID per workload across both sessions. Allow 24 hours per
suite and at least 25 GiB of scratch space per workload including cache,
input files and temporary graphs. Long sessions support disjoint
--workload shards. Only the full set can pass verification.

```sh
exp=reports/m5.3.1/experiments
bash "$exp/run.sh" --suite priority --seed 7301 --out "$LAB/priority"
bash "$exp/run.sh" --suite actions --seed 919 --out "$LAB/actions-919"
bash "$exp/run.sh" --suite actions --seed 7301 --out "$LAB/actions-7301"
bash "$exp/run.sh" --suite history --seed 7301 --out "$LAB/history"
bash "$exp/run.sh" --suite tails --seed 7301 --out "$LAB/tails"
```

The priority suite covers three native comparisons plus selection
and migration. History repeats the native arms over the full 92-key
union. Actions measures all 20 end points for one seed with eight
groups. Tails runs five groups over the 92-key union. A multishard
source must contain only finished shards named shard-W1 through
shard-W5 or the corresponding subset for priority. Repeat with a
fresh LAB and the same UUID map. The following packs one suite.

```sh
study=priority
seed=7301
source_dir="$LAB/priority"
target_dir="$LAB/priority-archive"
PYTHONPATH="$exp" python -O -c 'from archive import pack_suite
from pathlib import Path
import sys
_, source, target, suite, seed = sys.argv
pack_suite(Path(source), Path(target), suite, int(seed))' "$source_dir" "$target_dir" "$study" "$seed"
bash "$exp/verify.sh" --study "$study" --seed "$seed" --results "$target_dir"
```

The direction filter is rerun from individual Graph events. The native
summary compares the exact last medians. A classification needs two
matched sessions and an intervention. Runtime-only contrasts compare
the entire decoded document and require the same cubin and exactly
one changed device word. The independent Direct and Queue reserve
images instead hold the table fixed. Each loan stream records the
original item, eligibility, request result, dispatched ticket where
applicable, completion and rejoin on the same warp. These are separate
diagnostic calls. The final recorded lease ends before the complete
invocation exits. Its timestamp alone cannot identify a causal tail.

## Synthetic vLLM replay

Use a clean native build on one idle GPU with the installed vLLM 0.11.0
site, nsys with SQLite export and an absolute new scratch directory.
Allow 10 GiB and approximately 15 minutes. No checkpoint download is
required. The synthetic checkpoint uses seed 731. The existing smoke
drivers use Python assertions, so enable assertions during capture.
The A2 reader also runs with optimization enabled.

```sh
exp=reports/m5.3.1/experiments
export CUDA_VISIBLE_DEVICES=2 OUT="$LAB/service"
bash "$exp/service/run.sh"
python -O "$exp/verify.py" --service "$(git rev-parse HEAD)" --results "$OUT/service.json.xz"
```

The wheel is installed only in a local overlay. The first two scripts
produce the unmodified worker traces, generation results and forced
prefix. Eight fresh diagnostic workers observe two modes, two methods
and either the fixed prefill or the last call of four-step generation.
Process-local observers return each original result unchanged. Buffers
are initialized during warmup and cleared before generation. The final
call overwrites earlier rows. Padding rows are excluded from the oracle.
Only the fourth-step Graph record must carry a CUDA capture marker.
Read the four mode and step summaries in native, plugin order.
The archive retains all gate logits, IDs, probabilities, sampled vocabulary
scores, layer fingerprints, error witnesses and kernel events. Recreate
the large diagnostic tensors, local wheel and SQLite files with run.sh.

## Frame order and compact controls

Reopen the same physical captures used by the clock index. Use a new
output. The reader compares the trace digest, checks all ticket
lifetimes and reconstructs the largest marker reversal in each layer.
The committed compact record includes one low-window example and the
largest reversal where each exists. The full per-layer reduction
requires the original or regenerated captures and their matching clock
index. Times are ns on the recorded invocation.

```sh
exp=reports/m5.3.1/experiments
rev=$(git rev-parse 5840d71)
clocks="$exp/../results/clocks-5840d71.json.xz"
bash "$exp/rotation/run.sh" --lab "$LAB" --clocks "$clocks" --revision "$rev" --out "$LAB/rotation.json.xz"
bash "$exp/verify.sh" --rotation "$rev" --clocks "$clocks" --results "$exp/../results/rotation-5840d71.json.xz"
ctest --test-dir build/tests/lib --output-on-failure -R '^test_(dispatch|page_pool)$'
for mode in memcheck synccheck initcheck racecheck
do
  timeout 120 compute-sanitizer --tool "$mode" --kernel-name kns=retirement --error-exitcode 1 build/tests/lib/test_dispatch
done
```

For historical controls, archive.pack_suite stores all matched
subtrees once per key. Each direction contains the original CUDA
event durations in little-endian binary32 and its integer denominator.
The reader reconstructs the exact original floating point numbers
and normalized samples. A digest covers the canonical uncompressed
point, including every retry and the original reported quantiles.
For the oversized borrowing trace the packer first validates each
complete warp stream and checks the same counts after excluding
dispatches outside any loan. It preserves every offer, permission,
decision, claimed ticket, completion and return in physical warp order.
The standalone dispatch count and full packet digest bind this subset
to the original diagnostic run. The separate NPZ digest covers all
recorder events. Regenerate the raw diagnostic run to inspect the
standalone dispatch order. No raw timing observations are excluded.

Related UTF-8 records under typed, typed-dfc6965, workers, shared,
shared-repeat and shared-monitor share one XZ dictionary per directory.
Each entry carries the original member path, the complete uncompressed
payload and its SHA-256. The optional device monitor stays separate.
The verifier accepts either the loose generation directory or the
packed directory and rejects a mixture. Repacking checks equality of
all decompressed payloads. A regenerated gzip wrapper may differ.

```sh
python "$exp/bundle.py" unpack "$previous/typed" "$LAB/loose"
python "$exp/bundle.py" pack "$LAB/loose" "$LAB/repacked"
cmp "$previous/typed/records.json.xz" "$LAB/repacked/records.json.xz"
```

### Storage and launch edits

The contract driver keeps the 43 frozen probe names in cases.
The independent storage mapping contains thirteen stage-10 edits
of the normal W1 external and W5 internal entries. Compare each
observed error with its own required diagnostic and the exact
stage-10 SHA for that entry. Both normal and traced layouts are
covered in tests/lit/sched/storage.mlir. The older contracts command
still reopens the historical measurements. The new archive and both
release gates require the additional mapping.

### Repeated native comparisons and isolated interventions

Use one constant GPU UUID per key for both independent history runs
and the five-factor tails run. Follow the interpreter setup for the
priority suite. Each invocation writes to a new absolute path. Run
the two seeds independently. The optional workload shards must be
named shard-W1 through shard-W5 within each source directory. The
archive command validates all shards and refuses to overwrite.

```sh
exp=reports/m5.3.1/experiments
mkdir "$LAB/index"
for name in history-a history-b tails actions-919 actions-7301
do
    suite=${name%%-*}
    seed=7301
    if [ "$name" = actions-919 ]; then seed=919; fi
    bash "$exp/run.sh" --suite "$suite" --seed "$seed" --out "$LAB/$name"
    python -O "$exp/archive.py" --study "$suite" --seed "$seed" --lab "$LAB/$name" --out "$LAB/index/$name"
done
bash "$exp/verify.sh" --native-repeat --interventions --results "$LAB/index"
bash "$exp/verify.sh" --action-summary --seed 919 --results "$previous/actions-919-8bd2a8d"
```

For exact experimental provenance use the 8bd2a8d clean worktree
for collection and the new offline reader for packaging. The first
two history sessions cover the historical 52 plus the 80-key tail
with 40 shared keys. The repeat reader checks capture uniqueness,
inputs, rotations, UUID and commit across sessions. It reports
separate comparisons for R52 to R53, R53 to N and R52 to N.
Each includes both directions of evidence, actual allocations, last
observed lease timestamps, split and executor counts and layer
differences. A changed implementation, changed per-method work,
changed output, or remaining pair drift prevents a stable finding.
The additional switch requires the independent intervention suite.
The clocks are not aligned across diagnostic calls.

The action reader uses all keys and separately drops pairs with
remaining drift, with 10,000 key resamples stratified by workload.
Each resampled observation is a paired ratio of pooled last-attempt
medians. The result is descriptive for the four sampled routes, with
no adjustment for repeated tensor content. Hardware observations come
from plan and loan diagnostics outside timed graphs.

Loan compression stores a warp count, one byte per checked decision
and the dispatched ticket for each successful loan. Re-expansion
must reproduce the original selected packet stream byte for byte.
The archive retains the original full-stream digest and omitted
standalone count. Event durations, retries and denominators are
never pruned.

### Task and evidence index

From a clean checkout containing the indexed studies, run

```sh
exp=reports/m5.3.1/experiments
python -O "$exp/inventory.py" --results "$exp/../results" --out "$LAB/ledger"
bash "$exp/verify.sh" --inventory --results "$LAB/ledger"
```

This CPU-only command runs the optimized fault tests and copies the
inputs to a fresh output directory before adding ledger.json and
self-test.log. The four domains are frozen independently in inventory.py.
The human-maintained ledger.psv maps still-open work to observed
subsets. The checker joins E/P diagnostics and compiler outcomes to
the named records, validates source hashes and follows study member
inventories. This index covers multiple revisions for progress
tracking. Neither completeness of the index nor a status string
can satisfy a release gate.

### Matched split and placement controls

Use a fresh clean native installation with one free SM90 GPU. W1
uses seed 919, internal routing and B in 30, 31, 32, 46, 47, 64.
Allow 2 h and 10 GB of scratch space. Set LAB to an absolute path
outside the repository and run from the root.

```bash
exp=reports/m5.3.1/experiments
rev=$(git rev-parse HEAD)
bash "$exp/verify.sh" --placement-history
CUDA_VISIBLE_DEVICES=2 bash "$exp/placement/run.sh" --out "$LAB/placement"
PYTHONPATH="$exp" python -O "$exp/placement/pack.py" --lab "$LAB/placement" \
  --revision "$rev" --out "$LAB/placement.json.xz"
bash "$exp/verify.sh" --placement "$rev" --results "$LAB/placement.json.xz"
```

The collection and archive writer both check every physical frame,
all output replays, event identity, page coverage, release order,
phase-local permutation and the two different F1 comparisons.
The latter reopens the original NPZ files before writing anything.
The small archive retains their digests, an example window per split
layer and a byte per pair in ordinal order. Bits 0–1 and 2–3 identify
the two local groups, bit 4 records intersection of the two first-MMA
to drain intervals and bit 5 identifies a second-part final writer.
The reader recounts these fields, derives the expected per-worker page
loads, checks the complete schedules, actual control words, resource
records, graph outputs, both 50-event directions and any retries.
The reader cannot rederive a complete event stream from the byte array.
The command above regenerates the detailed trace. A run with
`--pilot 30` cannot enter the archive.

### Installed layout and service replay

Use the same typed, contracts, workers, fixed and shared commands in
the sections above. The post-D28 observations have their own root.

```bash
exp=reports/m5.3.1/experiments
rev=f429b6a2fdb9bbfffd3b52ac09c8b94ce39ec8da
old="$LAB/earlier-controls"
mkdir "$old"
git archive 8f612105c3f524a80a986fad75c886b8a7162c4c reports/m5.3.1/results/{layout-f429b6a,segments-c912339,workers,fixed,contracts} | tar -xf - -C "$old"
dir="$old/reports/m5.3.1/results/layout-f429b6a"
bash "$exp/verify.sh" --views --padded --results "$dir"
bash "$exp/verify.sh" --protocols "$rev" --results "$dir"
bash "$exp/verify.sh" --shared "$rev" --results "$dir"
bash "$exp/verify.sh" --action-summary --seed 7301 \
  --results reports/m5.3.1/results/actions-7301-8bd2a8d
```

### Default cut transitions and activation supply

Use the clean pinned installation and a new absolute LAB on an
idle SM90 GPU. Run these commands serially on that device. Use
only a previously unoccupied output path. The default sweep
includes B=1–80 followed by 128, 256, 512, 700 and 1024. Leave
at least 45 GB for prepared weights and raw traces and allow 2 h
per workload. The placement and activation readers use Python
and NumPy without CUDA.

```bash
exp=reports/m5.3.1/experiments
rev=$(git rev-parse HEAD)
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/$exp"
export CUDA_VISIBLE_DEVICES=2
timeout --kill-after=15s 25m python -u "$exp/placement/defaults.py" --out "$LAB/defaults"
cuts="$LAB/defaults/cuts.json.xz"
bash "$exp/verify.sh" --default-cuts "$rev" --results "$cuts"
bash "$exp/placement/run.sh" --edges "$cuts" --out "$LAB/edges"
python -O "$exp/placement/pack.py" --revision "$rev" --edges "$cuts" \
  --lab "$LAB/edges" --out "$LAB/edges.json.xz"
bash "$exp/verify.sh" --placement "$rev" --results "$LAB/edges.json.xz"
mkdir "$LAB/sources"
for w in W1 W4 W5
do
  bash "$exp/sources/run.sh" --workload "$w" --out "$LAB/sources/$w"
done
python -O "$exp/sources/pack.py" --lab "$LAB/sources" --revision "$rev" \
  --out "$LAB/sources.json.xz"
bash "$exp/verify.sh" --sources "$rev" --results "$LAB/sources.json.xz"
```

The edge archive includes the inspected default plan histograms.
For the supply study, only the B=1,4,16,64 natural cases are in
scope. The archive contains all graph samples and replay checks,
resolved tables and their device bytes, per-layer inputs, compacted
slot mappings, resident claims and NPZ digests. Each arm keeps
its effective costs. The reader reports supply and ownership
agreement relative to stream. Zero eligible rows means that the
row paths did not differ. The observations count requested
activation bytes and TMA boxes and the interval between first
observed packing work and last publication marker. Concurrent
work can overlap this interval. Full per-page timestamps are
regenerated by the commands above.

## X2 • Independent and coupled fragments

Use a clean native v9 installation with the explicit-control repair.
Allow one idle SM90 GPU and a fresh external directory with at least
5 GiB free. The two-hour watchdog applies to the entire suite. Run
from the repository root. The workload is W1 external hot:8 with
seed 919. Ordinary and traced builds share a resolved template per
frame budget. Only the ordinary builds enter the timing sample.

```sh
exp=reports/m5.3.1/experiments
rev=$(git rev-parse HEAD)
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/$exp"
bash "$exp/pairing/run.sh" --out "$LAB/pairing"
python -O "$exp/pairing/pack.py" --lab "$LAB/pairing" --revision "$rev" --out "$LAB/pairing.json.xz"
bash "$exp/verify.sh" --pairing "$rev" --results "$LAB/pairing.json.xz"
```

Every call compares the ordinary and traced device tables after
updating the selected strategy. Single-frame measurements explicitly
use self supply, no split and a fixed one-range lease target. Two-frame
measurements keep the compiled feed menu and use the actual source
prices and cuts. Read the delegate counts and matched domain before
attributing a change. The weight case compares two row8 groups with
one row16 group. The activation case compares a coupled Up with two
output bands against an independent two-state Up. Both use a row8 Down.

The archive keeps all lease coordinates and emitted work packets,
including group leaders, observed participants and actual delegated
feed. The raw trace digest also covers unrelated events. Decoding
restores the original JSON bytes before checking the member digest.
A reader then recomputes service words, individual split prices,
ownership and exact contributing page intervals. The verifier also
injects six faults after decoding. They exercise the request,
participant count, price, lost execution, changed device word with
a new digest and a missing raw event.

To repack an existing diagnostic bundle without changing its payload,
use the unmodified source and two fresh directories.

```sh
python -O "$exp/bundle.py" unpack "$SOURCE" "$LAB/plain"
python -O "$exp/bundle.py" pack "$LAB/plain" "$LAB/compact"
```

The common column encoder groups nonnegative integers in their
original row order. The first value and signed differences are
lossless modulo 2^64. Other fields including per-row suffixes,
CUDA and MLIR text retain their original representation. The bundle
reader checks every restored SHA. Packing compares every raw member
byte for byte. Do not substitute a successful outer checksum for
these comparisons.

## X4 • Sum granularity and ticket retirement

Use a clean native build with one idle SM90 GPU. Allow 10 GiB of
scratch space per workload and two hours per workload. The new
directory must not overlap a running comparison. No diagnostics or
extra copies run inside the ordinary timing graph.

```sh
exp=reports/m5.3.1/experiments
rev=$(git rev-parse HEAD)
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/$exp"
mkdir "$LAB/ack"
for w in W1 W5
do
  bash "$exp/ack/run.sh" --workload "$w" --out "$LAB/ack/$w"
done
python -O "$exp/ack/pack.py" --lab "$LAB/ack" --revision "$rev" --out "$LAB/ack.json.xz"
bash "$exp/verify.sh" --ack "$rev" --results "$LAB/ack.json.xz"
```

Normal uses one acknowledgement per 64 columns. Wide counts the
same 64-column contributions in 128-column events, including the
single-panel shared producers. Tight holds the total in-flight
ticket count to the frame capacity and preserves physical queue
storage. Joined delays frame return until the independent combine
warp has finished. Each intervention has a separate ABBA comparison
against normal. All use seed 919 and the same Direct rule. The full
trace reader reconstructs scope, split winners, ticket occupancy and
the completion order from the physical invocation. The archived
summary retains the terminal ticket, a digest of all ticket tuples,
the full trace digest and the command to regenerate the trace.
The last ticket tuple consists of CTA, ticket number, expert, part,
part count, active rows, panel count, panel row, reductions won,
enqueue, combine start, last sum marker, completion marker and
frame release marker. Marker times bound the corresponding device
operations. Counters inferred from geometry do not measure cache
traffic. The 96-column case runs in test_combine_unit.

## X5 • Remove unreachable resident storage

Use a clean native build, one idle SM90 device and 12 GiB of
scratch per workload. Each workload has a two-hour timeout.
The base is the fixed Direct build. Padded and trimmed use the
same smaller binary. Only the diagnostic padded image launches
that binary with the base dynamic shared memory request. Do not
install the padded artifact. Both pairs retain ordinary Graph calls
and separate trace replays. The archive records full event samples
and per-layer trace summaries and digests. Regenerate the raw
packets with the collector for a new ordering analysis.

```sh
exp=reports/m5.3.1/experiments
rev=$(git rev-parse HEAD)
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/$exp"
mkdir "$LAB/storage"
for w in W1 W4 W5
do
  bash "$exp/storage/run.sh" --workload "$w" --out "$LAB/storage/$w"
done
python -O "$exp/storage/pack.py" --lab "$LAB/storage" --revision "$rev" --out "$LAB/storage.json.xz"
bash "$exp/verify.sh" --storage "$rev" --results "$LAB/storage.json.xz"
```

The verifier expects all 15 natural keys on seed 919. It checks
launch bytes at individual captured nodes, the physical occupancy
limit, equal work and device words, distinct base and trimmed code
and identical padded and trimmed cubins. Four corruptions exercise
the resource, work, price table and executable checks. A pilot
covers B=4 only and cannot pass this reader.

### Segmented views and repeated losses

Collect views from clean c912339 on one idle SM90 device with
seed 919. Allow 15 minutes and 5 GiB scratch. The segmented reader
requires 30 records and runs two resealed corruption tests. The
padded reader remains available for the earlier 24-record audit.

```sh
exp=reports/m5.3.1/experiments
export OUT="$LAB/views" CUDA_VISIBLE_DEVICES=2
bash "$exp/typed/run.sh"
mkdir "$LAB/segments"
python -O "$exp/archive.py" --views-only "$(git rev-parse HEAD)" --lab "$LAB" --out "$LAB/segments/typed"
bash "$exp/verify.sh" --views --segmented --results "$LAB/segments"
bash "$exp/verify.sh" --native-repeat --interventions --results "$exp/../results/tails-8bd2a8d"
bash "$exp/verify.sh" --tail-summary --results "$exp/../results/tails-8bd2a8d"
bash "$exp/verify.sh" --priorities --results "$exp/../results/tails-8bd2a8d"
```

Follow the priority procedure three times at 8bd2a8d with seed
7301 on the same device per key. Place the first validated study in
priority-8bd2a8d and the independent repeats in tails-8bd2a8d under
priority-a and priority-b. Keep history-a, history-b and tails in
that same parent. The primary count is unchanged by these repeats.
All timing files retain the original events. Projection files use
event_codec.decode to restore the binary32 events and denominators.

### Detector controls

Use a clean 2acf65e native tree with its own installed package and
built CUDA tests. Select an idle GPU, allow 30 minutes, 2 GiB and
a 240 second limit per detector invocation. A failed tool returns
nonzero after all independent probes. Retain the failures for
analysis. Packaging a failure does not approve a safety check.

```sh
exp=reports/m5.3.1/experiments
export OUT="$LAB/barriers" JQ_NATIVE_ROOT="$LAB/storage-clean" CUDA_VISIBLE_DEVICES=2
bash "$exp/barriers/run.sh"
PYTHONPATH="$exp" python -O "$exp/barriers/pack.py" --lab "$OUT" --out "$LAB/barriers.json.xz"
```

### X4 • Wider acknowledgement sweep

Use the X4 environment, one independent directory per session and one idle
GPU per workload. Keep a key on the same UUID across sessions. The
additional mode covers all five models with natural routing at B=1, 8,
16, 64, 256, 512 and 1024. It withdraws wide acknowledgements only.
Plan for up to two hours and 15 GiB per workload. The pilot subset at
B=1 and 1024 checks the small and large trace envelopes.

```sh
exp=reports/m5.3.1/experiments
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/$exp"
mkdir "$LAB/broad"
for w in W1 W2 W3 W4 W5
do
    bash "$exp/ack/run.sh" --broad --workload "$w" --out "$LAB/broad/$w"
done
python -O "$exp/ack/pack.py" --broad --revision "$(git rev-parse HEAD)" --lab "$LAB/broad" --out "$LAB/wide.json.xz"
bash "$exp/verify.sh" --wide "$(git rev-parse HEAD)" --results "$LAB/wide.json.xz"
```

The 35-key and ten-key readers have disjoint required populations.
Both reject missing or premature completion, damaged occupancy, wrong
counts and a changed work domain.

### Release qualification and router precision

The 240 independent cases in the qualification catalog cover 11
implementations. Rebuild them on the actual release revision. Allow
up to 12 hours per backend and 12 GiB per method if all generated
weights are kept. The qualification wrapper runs methods sequentially
on one idle GPU. Independent method directories may also be collected
with peers/run.sh on separate idle devices before catalog creation.
The pre-fix catalog is a counterexample and only supplies offline
verifier tests. Its revision does not authorize a subsequent build.

```sh
exp=reports/m5.3.1/experiments
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/$exp"
python -O "$exp/peers/catalog.py" --lab "$LAB/peers" --out "$LAB/qualification.json.xz"
bash "$exp/verify.sh" --catalog --results "$LAB/qualification.json.xz"
bash "$exp/verify.sh" --release regression --seed 7301 --results "$LAB/results/regression"
bash "$exp/verify.sh" --release holdout --seed "$FRESH_SEED" --results "$LAB/results/holdout"
```

The single catalog command is an alternative to the wrapper's
last two steps. Never overwrite an existing catalog. For workload
shards place the registration and catalog at LAB, above the suite
directory. The holdout registration records the clean source, seed,
time, policy, calibration, input and analysis sources, tuning tables
and qualifying runs. Do not inspect or generate holdout tensors
before registration. The registration cannot certify that an operator
has never used an unrecorded seed.

A release comparison uses all implementations passing every required
case for that workload. The two Jacquard methods are R53 and the
ordinary automatic entry. The measured native rows with explicitly
disabled automatic tuning are descriptive only. The reader checks
captured nodes separately from the uninstrumented timing observations.
Every authorized method must still pass rotation-specific numerical
admission on the actual release input. A failed group prevents a
publication and is retained for diagnosis. Tables include a sensitivity
estimate retaining the first canonical key in each content group,
and 10,000 paired key resamples stratified by workload within each
reported population. Each replicate preserves stratum counts.
Selection and migration on the regression tail remain separate.

To reproduce the router counterexample run the following commands
from the new driver with the corresponding native environment active
for each revision. Use one fixed idle UUID, 5 GiB scratch per run
and 20 minutes per invocation. The negative control uses the c912339
checkout. The positive control uses the repaired adapter. The reader
checks the exact same graph input, router, weights and logits before
comparing the two precision hypotheses.

```sh
exp=reports/m5.3.1/experiments
JQ_NATIVE_ROOT="$NATIVE" OUT="$LAB/rounding-$label" bash "$exp/rounding/run.sh"
bash "$exp/verify.sh" --rounding "$LAB/rounding-original/observation.json.xz" --results "$LAB/rounding-fixed/observation.json.xz"
```

### X4 repeats and independent peer qualification

Repeat the broad sweep from 8e0ca8f under separate absolute roots
for sessions a and b. Preserve each workload's UUID. The following
reader takes the two original compressed sweeps, reconstructs all events
and requires byte equality before storing the pair. It also runs three
negative controls for a duplicated session, changed SASS and changed
ticket order. Allow 1 GiB of host RAM. Verification needs no GPU.

```sh
exp=reports/m5.3.1/experiments
res=reports/m5.3.1/results
sha=$(git rev-parse 8e0ca8f)
PYTHONPATH="$exp" python -O "$exp/ack/repeat.py" --revision "$sha" \
    --sessions "$LAB/a/wide.json.xz" "$LAB/b/wide.json.xz" --out "$LAB/pair.json.xz"
bash "$exp/verify.sh" --wide-repeat "$sha" --results "$res/wide-8e0ca8f.json.xz"
bash "$exp/verify.sh" --rounding "$res/rounding-c912339.json.xz" --results "$res/rounding-dcaf0d5.json.xz"
bash "$exp/verify.sh" --catalog --results "$previous/qualification-dcaf0d5.json.xz"
```

The two calibration-independent router observations use the same device.
The admission catalog is version-specific. Generate a fresh catalog on
the build under test before release collection.

### Linking physical execution to measured graphs

Use a separate active native environment for dcaf0d5 and an absolute
path to the clean experiment checkout in exp. Keep each workload on
the UUID used for its timing study. The following commands assume that
smoke and mechanisms have already run at seed 919. Each suite can be
sharded by workload as above. Allow 12 hours per physical workload,
two hours per population and scratch space for all weights and traces.
Run on one idle device at a time per key. The ceiling suites accept
a separate diagnostic driver and record its revision and file digest.
Use the registered native driver for the release.

```sh
export JQ_NATIVE_ROOT=/scratch/qualified
export CUDA_VISIBLE_DEVICES=0
exp=/scratch/experiment-checkout/reports/m5.3.1/experiments
for cap in 160 192; do
  bash "$exp/run.sh" --suite "ceiling$cap" --seed 919 --out "$LAB/ceiling$cap"
done
for i in 0 1 2 3 4 5 6; do
  bash "$JQ_NATIVE_ROOT/reports/m5.3.1/experiments/timeline/run.sh" --index "$i" --out "$LAB/clocks-$i"
  bash "$exp/verify.sh" --timeline "$LAB/clocks-$i" > "$LAB/timeline-$i.json"
done
mkdir "$LAB/order"
for w in W1 W2 W3 W4 W5; do
  bash "$JQ_NATIVE_ROOT/reports/m5.3.1/experiments/levels/run.sh" --dot --workload "$w" --out "$LAB/dense-$w"
  bash "$exp/order/run.sh" --workload "$w" --lab "$LAB" --out "$LAB/order/$w"
done
for i in 0 1 2 3 4 5; do
  bash "$exp/distribution/run.sh" --lab "$LAB" --case "$i" --out "$LAB/dist-$i"
done
```

Population order is W1 natural B=1 and 64, W3 hot:8 B=1024, W4
and W5 natural B=1024, then W1 external using the captured first
layer at B=1. The reader rebuilds all graph denominators, task counts
and per-expert score vectors. The parent digest covers the entire
original timing point. The physical reader uses the seven timeline
inputs and observes the remaining 90 keys in separate calls. These
instrumented replays are excluded from ranking.

The commands below check the retained six-key sample, including
the known timing disturbance in one separate W4 trace.

```sh
res="$exp/../results"
bash "$exp/verify.sh" --paired smoke --results "$res/smoke-interrupted-dcaf0d5"
bash "$exp/verify.sh" --paired smoke --results "$res/smoke-dcaf0d5"
bash "$exp/verify.sh" --clock-pairs "$res/physical-dcaf0d5.json.xz" --results "$res/smoke-dcaf0d5"
previous=$(mktemp -d)
res_path=reports/m5.3.1/results
git archive 12874486e2874edfb46e5c12cb9ddd32ddc733ac "$res_path/segments-dcaf0d5" | tar -xf - -C "$previous"
bash "$exp/verify.sh" --views --segmented --results "$previous/$res_path/segments-dcaf0d5"
bash "$exp/verify.sh" --shared dcaf0d5111459ff16c9af849eb1e4129b8ed40a6 --results "$previous/$res_path/segments-dcaf0d5"
python -O "$exp/gates.py" --lab "$LAB" --smoke "$LAB/results/smoke" --out "$LAB/physical.json.xz"
bash "$exp/verify.sh" --isolation original --results "$LAB/results"
bash "$exp/verify.sh" --isolation full --results "$LAB/results"
```

The complete archive requires the protocol inputs, ceilings, physical
and population data, peer qualification and the detector packet.
The archive command generates the ledger and the fault log itself. The current
historical coverage index is partial and cannot sign a new release.

### Isolation during long runs

On a shared host use a new log for each invocation. The supervisor
samples the selected UUID with NVML and never initializes CUDA.
The program it starts still performs its own admission. For example,
with the normal Python environment and a new absolute LAB directory:

```bash
exp=reports/m5.3.1/experiments
python bench/jqbench/guard.py --gpu 0 --wait 21600 --slack-mib 64 \
  --out "$LAB/guard.jsonl.gz" -- bash "$exp/run.sh" --suite smoke --seed 919 --out "$LAB/smoke"
```

Here the device must stay idle over five one-second observations.
The 64 MiB tolerance covers background allocations on the test host.
It is a supervisor parameter and has no effect on the schedule.
During a run an external compute client or excess device memory on
both sides of the client query invalidates the run. For excess memory
only, a second sample 20 ms later confirms the mismatch and both
samples remain in the log. Treat nonzero
status, truncation or a missing exit record as an incomplete trial.
Keep such directories separate and start a new trial in a fresh
directory. Sampling can miss a short external job or reject a client
which exited during inspection.

### Crossed X4 and safety diagnostics

Set CUDA_VISIBLE_DEVICES to one idle UUID. Use the same UUID for both
directions of each workload. JQ_NATIVE_ROOT identifies the clean build
corresponding to the active interpreter. Allow two hours per invocation
and external scratch for weights and full event traces. The supervisor
above can wrap each invocation.

```bash
exp=$PWD/reports/m5.3.1/experiments
export PYTHONPATH="$exp" JQ_NATIVE_ROOT
sha=$(git -C "$JQ_NATIVE_ROOT" rev-parse HEAD)
for model in W1 W2 W3 W4 W5; do
  mkdir -p "$LAB/cross/$model"
  for dispatch in direct queue; do
    bash "$exp/ack/run.sh" --workload "$model" --cross "$dispatch" --out "$LAB/cross/$model/$dispatch"
  done
done
python -O "$exp/ack/cross.py" --lab "$LAB/cross" --revision "$sha" --out "$LAB/wide-cross.json.xz"
bash "$exp/verify.sh" --wide-cross "$sha" --results "$LAB/wide-cross.json.xz"
```

The detector runner returns a failure after collecting all available
observations. Preserve the failure and package the observations even
if the detector reports a native hazard. A failed compile or timeout
does not qualify as a detector finding.

```bash
OUT="$LAB/detector-run" bash "$exp/barriers/run.sh"
python -O "$exp/barriers/pack.py" --lab "$LAB/detector-run" --out "$LAB/detectors.json.xz"
bash "$exp/verify.sh" --detectors "$sha" --results "$LAB/detectors.json.xz"
```

### Additional regression controls

Use the normal native and peer environments. Keep the release UUID
for the matching key across every session. Each suite below also
accepts --workload with a separate shard-W1 through shard-W5 directory.
Run the two actions suites and the two independent native sessions
before aggregating. Allow a day per suite on a single idle GPU.
The action suites isolate eight changes. The tails suite repeats
five of them on the union of the historical losses and the tail.

```bash
for seed in 919 7301; do
  bash "$exp/run.sh" --suite actions --seed "$seed" --out "$LAB/actions-$seed"
done
for session in a b; do
  bash "$exp/run.sh" --suite history --seed 7301 --out "$LAB/history-$session"
done
bash "$exp/run.sh" --suite tails --seed 7301 --out "$LAB/tails"
```

Once a release is complete, revalidate the raw release to derive the
additional cases. The following command prints those keys. For the
holdout use its registered seed only after the freeze and complete
release. The 92 regression controls never cover a holdout observation.

```bash
python -O -c 'import sys,pathlib,followup;print(followup.domain(pathlib.Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]))' "$LAB" "$seed" "$sha"
```

When the set is nonempty run both sessions, with label equal to
regression or holdout for the corresponding seed. The driver and
archive independently reconstruct the domain. Store only workloads
which contain additional keys when sharding. No followup directory
is accepted for an empty set.

```bash
for session in a b; do
  bash "$exp/run.sh" --suite followup --seed "$seed" --out "$LAB/followup-$label-$session"
done
```

Archive and G1 derive regressions.json.xz from the checked studies.
The signed direction of a change, actual transfers and whether work
matched are observations. These records cannot establish a cause by
themselves.

### Additional release evidence and troubleshooting

For vLLM 0.11 launches under the monitor, place the ordinal adapter
between the monitor and the suite. The adapter checks both device
count and the UUID with the active interpreter before the suite
loads a workload. Preserve the original device order if the caller
already provides a verified numeric selector outside the monitor.

```bash
python bench/jqbench/guard.py --gpu 0 --wait 21600 --slack-mib 64 \
  --out "$LAB/run.jsonl.gz" -- bash "$exp/ordinal.sh" bash "$exp/run.sh" \
  --suite regression --seed 7301 --out "$LAB/regression"
bash "$exp/visibility/run.sh" --out "$LAB/exchange.json.xz"
bash "$exp/verify.sh" --visibility "$sha" --results "$LAB/exchange.json.xz"
```

The visibility study runs one two-warp exchange at a time with
a 240-second process timeout. Check ordinary payloads and detector
summaries separately. The archive is written before propagating a
detector finding. Pilot results are ineligible for the formal reader.
The distribution driver similarly writes failure.json on an oracle
mismatch. CPU dot products help distinguish a failed output from a
bad reference or a bad concatenation. An exception remains fatal.

Use a separate `$LAB/withdrawals` directory for the compact studies
below. All filenames have the suffix .json.xz. Use the named readers
above to check each file separately before archive.sh. The archive
does its own recomputation. Physical clocks used for rotation come
from the same seven raw captures as the corresponding timing study.

| Basename | Producer |
|---|---|
| sources, pairing | sources/pack.py, pairing/pack.py |
| placement, edges | placement/pack.py with the original six sizes and separately with --edges |
| ack, wide, wide-cross | ack/pack.py, ack/repeat.py, ack/cross.py |
| storage | storage/pack.py |
| clocks, rotation | clock_index.py, rotation/read.py |
| retry-a, retry-b | retries/index.py on the two independent sessions |
| W1-natural, W1-mixed, W4-natural, W4-mixed, W5-natural, W5-mixed | diagnostics.py --single-row |

For the early 91908a8 per-warp capture, --timeline expands the
checked files in a temporary directory. Use the following for direct
inspection. The original NPZ digests survive the transformation.
The restore operation refuses a change in binary representation.

```bash
PYTHONPATH="$exp" python "$exp/timeline/records.py" unpack \
  "$previous/timeline-91908a8" "$LAB/unpacked"
PYTHONPATH="$exp" python "$exp/timeline/records.py" pack \
  "$LAB/unpacked" "$LAB/repacked"
bash "$exp/verify.sh" --timeline "$LAB/repacked"
```

### Recompute the matched resource groups at dcaf0d5

Use a fresh scratch root and keep the three populations separate.
The ordinary six points include the earlier 200-register request.
The other two requests are additional full-layer measurements. Each
diagnostic pair has its own F1 capture. The original and repeated
physical observations remain separate.

```bash
exp=reports/m5.3.1/experiments
res=reports/m5.3.1/results
compare=$(mktemp -d)
for study in smoke ceiling160 ceiling192; do
  cp -R "$res/$study-dcaf0d5" "$compare/$study"
done
bash "$exp/verify.sh" --isolation full --results "$compare"
bash "$exp/verify.sh" --clock-pairs "$res/physical-repeat-dcaf0d5.json.xz" \
  --results "$res/smoke-dcaf0d5"
native=$(git rev-parse dcaf0d5)
previous=$(mktemp -d)
res_path=reports/m5.3.1/results
git archive 12874486e2874edfb46e5c12cb9ddd32ddc733ac "$res_path/segments-dcaf0d5" | tar -xf - -C "$previous"
bash "$exp/verify.sh" --protocols "$native" --results "$previous/$res_path/segments-dcaf0d5"
bash "$exp/verify.sh" --shared "$native" --results "$previous/$res_path/segments-dcaf0d5"
bash "$exp/verify.sh" --detectors "$(git rev-parse 2acf65e)" \
  --results "$res/barriers-2acf65e.json.xz"
```

The last invocation must fail with native sanitizer findings. The
intermediate directories have neither the full matrix nor release
authority. Do not rename them in place to satisfy a gate.

### Descriptor write ordering

Use two clean native installations on the same idle UUID, with the
same test driver containing the fix. The native root must match the
interpreter and its packaged extension. A negative control passes only
when both delayed snapshots report a positive overwritten byte count.
An import error, a failed address-reuse check or a timeout is invalid.
The Python constructor uploads a schedule before calling the native
constructor. The runtime test deliberately schedules the preceding
read at this latter boundary and checks the reused allocation.
Allow 20 minutes for both compilations and the synthetic graph.

```bash
driver="$FIXED_ROOT/reports/m5.3.1/experiments"
JQ_NATIVE_ROOT="$OLD_ROOT" PATH="$OLD_ENV/bin:$PATH" \
  bash "$driver/streams/run.sh" --expect-overwrite --out "$LAB/before.json.xz"
JQ_NATIVE_ROOT="$FIXED_ROOT" PATH="$FIXED_ENV/bin:$PATH" \
  bash "$driver/streams/run.sh" --out "$LAB/after.json.xz"
bash "$driver/verify.sh" --stream-pair "$LAB/before.json.xz" \
  --results "$LAB/after.json.xz"
```

Use dcaf0d5 as the old native installation. The paired check requires
matching device, harness, tensor framework and toolkit. It checks two
fresh native processes per installation. These are setup correctness
probes. No delayed operation is part of a timed graph.

### Intra-warp publication and partial regression evidence

Use the tested checkout as JQ_NATIVE_ROOT. The frame study compiles
the actual worker test twice, then removes the publication sync in an
external include overlay for the negative control. It neither patches
the checkout nor changes a production build. It requires the original
read/write warning at the fixture for that one withdrawal. Set aside
one idle GPU and ten minutes. The partial W5 command verifies the exact
60-key stratum and labels the result partial. The full --release and
--gate commands still require every workload.

```bash
exp=reports/m5.3.1/experiments
res=reports/m5.3.1/results
bash "$exp/verify.sh" --stream-pair "$res/stream-order/qualified.json.xz" \
  --results "$res/stream-order/stream-clean.json.xz"
bash "$exp/frames/run.sh" --out "$LAB/frame.json.xz"
bash "$exp/verify.sh" --frame-handoff "$(git rev-parse HEAD)" --results "$LAB/frame.json.xz"
bash "$exp/verify.sh" --regression-shard W5 --results "$previous/regression-W5-dcaf0d5"
bash "$exp/verify.sh" --visibility "$(git rev-parse dcaf0d5)" \
  --results "$res/visibility-dcaf0d5.json.xz"
```

The last command returns 2 for the unresolved visibility finding.

### Physical evidence audit

The following checks use the local partial archive only. The detector
command must reject this particular archive. The code below checks both
the exit status and the rejection category. Use a fresh temporary path
for the diagnostic message.

```bash
exp=reports/m5.3.1/experiments
res=reports/m5.3.1/results
rev=8f612105c3f524a80a986fad75c886b8a7162c4c
bash "$exp/verify.sh" --self-test
bash "$exp/verify.sh" --frame-handoff "$rev" --results "$res/frames-8f61210.json.xz"
bash "$exp/verify.sh" --protocols "$rev" --results "$res/segments-8f61210"
bash "$exp/verify.sh" --views --segmented --results "$res/segments-8f61210"
bash "$exp/verify.sh" --shared "$rev" --results "$res/segments-8f61210"
bash "$exp/verify.sh" --paired mechanisms --results "$res/mechanisms-dcaf0d5"
bash "$exp/verify.sh" --claim-streams "$res/streams-dcaf0d5.json.xz" \
  "$res/smoke-dcaf0d5" --results "$res/mechanisms-dcaf0d5"
bash "$exp/verify.sh" --regression-shard W1 --results "$previous/regression-W1-dcaf0d5"
log=$(mktemp)
status=0
bash "$exp/verify.sh" --detectors "$rev" --results "$res/barriers-8f61210.json.xz" 2>"$log" || status=$?
test "$status" = 2 && grep -Fx 'rejected: native sanitizer failures' "$log"
```

For the matched subset in the report use the rows of the paired
mechanism result, requiring both allocation equalities. For the
clean subset also require an empty final drift map. Compute geometric
means over the last ratios. The physical comparison returns pairs in
F0 versus F1 and F1 versus F2 order. Sum exact and permutation over
layers. Sum same_ctas and ctas over active CTA instances across the
same keys. Ticket numbers alone never define a WG's local order.

For a new intermediate study, use the native jobs described in
[Linking physical execution](#linking-physical-execution-to-measured-graphs).
The first command below needs all 97 physical observations. The
population command uses cases 0, 1, 3 and 4 and the six-key parent
suite. The full gate additionally consumes 2 and 5. Run these
commands with the offline driver checkout on PYTHONPATH.

```bash
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/$exp"
python -O "$exp/order/streams.py" --lab "$LAB" --out "$LAB/streams.json.xz"
python -O "$exp/gates.py" --lab "$LAB" --smoke "$LAB/results/smoke" \
  --out "$LAB/distribution.jsonl.xz" --projections
bash "$exp/verify.sh" --smoke-projections "$LAB/distribution.jsonl.xz" \
  --results "$LAB/results/smoke"
```

## Call reconstruction

The 951b7f1 repeat covers four measurement suites with their own
admission catalog. It is an intermediate diagnostic. Run this from
the repository root to reproduce the counts and contrasts. The
full gate requires the corresponding physical observations too.

```bash
set -euo pipefail
exp=reports/m5.3.1/experiments
r=reports/m5.3.1/results/calls-951b7f1
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/$exp"
python -O - "$r" <<'PY'
import lzma, sys
from pathlib import Path
from statistics import geometric_mean
from archive import check_suite, point_record
from attribution import summarize
from gates import graph_coverage
from isolation import evaluate
from matrix import ATTRIBUTION, SUITES
from peers.catalog import classify
root = Path(sys.argv[1])
catalog = classify((root / "qualification.json.xz").read_bytes())
drivers, captures = {}, set()
for label in ATTRIBUTION:
    source = root / label
    check_suite(source, label, SUITES[label], 919, drivers=drivers, captures=captures)
    rows = [point_record(line) for f in sorted(source.glob("points-*.jsonl.xz"))
            for line in lzma.decompress(f.read_bytes()).splitlines()]
    records = [graph_coverage(p, catalog) for p in rows]
    methods = sum(len(g["admission"]) for p in rows for g in p["groups"].values())
    print(label, len(rows), methods, sum(r["calls"] for r in records))
    if any(r["missing"] for r in records):
        raise SystemExit("incomplete call record")
print("unique captures", len(captures))
print("driver revisions and digests", drivers)
print("matched budgets", evaluate(root)["isolated"])
study = summarize(root / "mechanisms", "mechanisms")
for name in ("rows", "bridges"):
    rows = study[name]
    print(name, len(rows), sum(r["layers"] for r in rows), sum(bool(r["drift"]) for r in rows))
    metrics = ("F0/peer", "F1/F0", "F1b/F1a", "F2/F1", "N/peer", "R53/N")
    clean = [r for r in rows if not r["drift"]]
    matched = [r for r in clean if all(m["equal"] for m in r["allocations"].values())]
    for subset in (rows, clean, matched):
        print(len(subset), *[geometric_mean(r["last"][k] for r in subset) for k in metrics])
for label, scope in study["estimates"].items():
    if label.startswith("batch"):
        print(label, scope["F0/peer"]["last"]["count"],
              *[scope[k]["last"]["geomean"] for k in metrics])
PY
bash "$exp/verify.sh" --clock-pairs "$r/physical.json.xz" --results "$r/smoke"
python -O - "$r/physical.json.xz" <<'PY'
import json, lzma, sys
from statistics import median
fields = ("first_issue", "first", "last", "last_combine", "last_notify",
          "duration", "uncovered", "gap_union")
for doc in json.load(lzma.open(sys.argv[1])):
    for arm in doc["arms"]:
        print(arm["method"], *[round(median(x[k] for x in arm["layers"]) / 1000, 2)
                              for k in fields],
              median(x["shared"] for x in arm["layers"]) / 1000 if arm["layers"][0]["shared"] is not None else None)
PY
```

## Graph evidence repeat

The formal G0 and G1 readers share a capture set and a driver digest
map across suites. Only the two isolated register ceilings may use a
driver from a different clean checkout. A release shard also requires
a measurement stamp. The recorded invocation must select the archived
suite, seed and workload, if sharded. Neither an absolute path nor an
updated archive hash authenticates a script. The holdout compares
its script digest with the registration. Older standalone summaries
with no stamp cannot enter a formal gate.

These commands operate on the checked-in development observations.
Set `r` to a fresh absolute scratch directory outside this tree.
The reindex command preserves the origin of the clean E/P fault run
and reconstructs the progress rows from source records. It does not
create a native release ledger. The combined archive covers 97 mechanism keys. Four complete
regression strata and the interrupted W4 prefix cannot establish
a release. G0 and G1 still reject this partial root.

```bash
set -euo pipefail
exp=reports/m5.3.1/experiments
res=reports/m5.3.1/results
ref=8f61210
r=$(mktemp -d)
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/$exp"
bash "$exp/verify.sh" --self-test
bash "$exp/verify.sh" --inventory
python -O "$exp/inventory.py" --results "$res" --out "$r/rebuilt" --reindex "$res/self-test.log"
cmp "$res/ledger.json" "$r/rebuilt/ledger.json"
bash "$exp/verify.sh" --catalog --results "$res/qualification-$ref.json.xz"
bash "$exp/verify.sh" --paired smoke --results "$res/smoke-$ref"
bash "$exp/verify.sh" --clock-pairs "$res/physical-$ref.json.xz" --results "$res/smoke-$ref"
bash "$exp/verify.sh" --smoke-projections "$res/distribution-$ref.jsonl.xz" --results "$res/smoke-$ref"
bash "$exp/verify.sh" --extra-diagnostics "$ref" --results "$res"
bash "$exp/verify.sh" --isolation full --isolation-ref "$ref" --results "$res"
bash "$exp/verify.sh" --paired mechanisms --results "$res/mechanisms-$ref"
bash "$exp/verify.sh" --claim-streams "$res/streams-$ref.json.xz" "$res/smoke-$ref" --results "$res/mechanisms-$ref"
for w in W1 W2 W3 W5; do
  bash "$exp/verify.sh" --regression-shard "$w" --results "$res/regression-$w-$ref"
done
bash "$exp/verify.sh" --capture-windows "$ref" --results "$res"
bash "$exp/verify.sh" --projections W1 --dot --results "$res/W1-projections-$ref.jsonl.xz"
for w in W1 W2 W3 W4 W5; do
  bash "$exp/verify.sh" --projections "$w" --dot --complete-projections --results "$res/$w-strict-$ref.jsonl.xz"
done
status=0
bash "$exp/verify.sh" --projections W1 --dot --complete-projections \
  --results "$res/W1-projections-$ref.jsonl.xz" 2>"$r/incomplete" || status=$?
test "$status" = 2
grep -Fx "rejected: measurement driver" "$r/incomplete"
status=0
bash "$exp/verify.sh" --release regression --seed 7301 --results "$res/regression-W1-$ref" 2>"$r/shard" || status=$?
test "$status" = 2
grep -F 'point coverage' "$r/shard"
python - "$res/physical-$ref.json.xz" <<'PY'
import json, lzma, statistics, sys
fields = "first_issue first last last_combine last_notify duration uncovered gap_union".split()
with lzma.open(sys.argv[1]) as source:
    for doc in json.load(source):
        arm, = [a for a in doc["arms"] if a["method"] == "jq-f1"]
        print(arm["stamp"]["key"], *[
            round(statistics.median(row[k] for row in arm["layers"]) / 1000, 2)
            for k in fields
        ])
PY
```

For a fresh run use the native preparation, collection and monitoring
steps in [Linking physical execution](#linking-physical-execution-to-measured-graphs)
and [Isolation](#isolation-during-long-runs). Keep each workload and its
physical comparisons on the same UUID. Use one guard per job, including
the individual clock and population indices. Here `LAB` holds the
uncompressed native results, `LAB/guards` holds the successful logs
and `LAB/quarantined` holds interrupted runs. Use a new destination.
The following commands reconstruct the specific 8f61210 development archive, including the historical W4 interruption. Use the full archive commands below for new runs. Start after the peer qualification
packet has been collected. The monitor reads all five strict repeats from LAB/strict-Wn with their strict-Wn guard logs. The W1 hot sweep at the native revision can
only provide exploratory data. To collect strict shape data run the
current clean measurement checkout's `levels/run.sh` with `JQ_NATIVE_ROOT`
pointing to the native installation's clean checkout, its interpreter
active, a fresh output path and `--dot`. Require `--complete-projections`
in addition to the shape and dot flags for those observations.

```bash
out="$r/pack"
mkdir "$out"
cp "$LAB/qualification.json.xz" "$out/qualification-$ref.json.xz"
python - "$LAB" "$out" "$ref" <<'PY'
import gzip, sys
from pathlib import Path
from archive import pack_suite, write_once
from event_codec import pack
from projection_check import ROWS
lab, out = map(Path, sys.argv[1:3])
ref = sys.argv[3]
for name in ("smoke", "ceiling160", "ceiling192", "mechanisms"):
    pack_suite(lab / name, out / f"{name}-{ref}", name, 919)
raw = b"".join(gzip.decompress((lab / "dense-W1" / f"rows-{m}.jsonl.gz").read_bytes()) for m in ROWS)
write_once(out / f"W1-projections-{ref}.jsonl.xz", pack(raw))
for w in ("W1", "W2", "W3", "W4", "W5"):
    retry = b"".join(gzip.decompress((lab / f"strict-{w}" / f"rows-{m}.jsonl.gz").read_bytes()) for m in ROWS)
    write_once(out / f"{w}-strict-{ref}.jsonl.xz", pack(retry))
PY
for w in W1 W2 W3 W5; do
  python -O "$exp/archive.py" --regression-shard "$w" --lab "$LAB/regression/shard-$w" --out "$out/regression-$w-$ref"
done
python -O "$exp/interrupted.py" --lab "$LAB" --out "$out/interrupted-$ref.json.xz"
xz -c "$LAB/regression/shard-W4/failed-0187.json" > "$out/W4-oom-$ref.json.xz"
python -O "$exp/order/streams.py" --lab "$LAB" --out "$out/streams-$ref.json.xz"
python -O "$exp/gates.py" --lab "$LAB" --smoke "$out/smoke-$ref" --out "$out/physical-$ref.json.xz"
python -O "$exp/gates.py" --lab "$LAB" --smoke "$out/smoke-$ref" --projections \
  --out "$out/distribution-$ref.jsonl.xz"
python - "$LAB" "$out" "$ref" <<'PY'
import sys
from pathlib import Path
from gates import additional
additional(Path(sys.argv[2]), sys.argv[3], lab=Path(sys.argv[1]))
PY
python -O "$exp/monitors.py" --lab "$LAB" --results "$out" --ref "$ref" --out "$out/windows-$ref.json.xz"
```

## Independent attribution archive

Use a clean reader checkout with its progress fixtures available for
the optimized self-test. A fresh destination is required. Build the
native protocols, qualification packet, detector logs, smoke,
mechanisms, ceiling160 and ceiling192 first. Collect all seven clock
diagnostics, the other order cases, six distributed projections and
five strict shape sweeps as described above. Each shape sweep must use
the native workload UUID. Put its output under `LAB/dense-Wn`. The
pre-retry sweeps in the development packet cannot be used here.
Run the detector packer even when a detector reports a failure.
The native results remain visible and will prevent sign-off.

```bash
exp=reports/m5.3.1/experiments
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/$exp"
bash "$exp/archive.sh" --gate G0 --lab "$LAB" --out "$LAB/attribution"
bash "$exp/verify.sh" --gate G0 --results "$LAB/attribution"
```

The first command is a lossless collection and consistency check.
The second reopens the trials, checks the derived tables, requires
the actual ordinary graph boundaries on every admission, and tests
the gate obligations. No holdout or release results are needed for
these two commands. G1 remains the archive default and uses a
different fresh output directory. It additionally reads both release
suites, the frozen registration, the two native tail sessions, action
studies, followups and withdrawals. Both archives create their own
`ledger.json` and `self-test.log` from validated observations. Their
self-test stamp records the clean reader checkout. A native measurement
keeps its own revision. A manual progress ledger is never a release
input.

For the complete 8f61210 mechanism population, use the merged
archive above. Group regular keys and captured bridges separately.
The following script checks identification against the same admission
catalog and recomputes the matched allocation panel. The first clean
common budget follows the order in the study definition, independently
of the measured ratios. This statistic is descriptive.

```bash
exp=reports/m5.3.1/experiments
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/$exp"
python -O - <<'PY'
from pathlib import Path
from statistics import geometric_mean
import attribution, gates, isolation
from peers.catalog import classify
root = Path("reports/m5.3.1/results")
ref = "8f61210"
catalog = classify((root / f"qualification-{ref}.json.xz").read_bytes())
seen = set()
for label in ("smoke", "ceiling160", "ceiling192", "mechanisms"):
    path = root / f"{label}-{ref}"
    points = isolation.points(root, label, seen, directory=path)
    views = [gates.graph_coverage(p, catalog) for p in points.values()]
    print(label, len(views), sum(len(item["missing"]) for item in views))
study = attribution.summarize(root / f"mechanisms-{ref}", "mechanisms")
for key in ("rows", "bridges"):
    rows = study[key]
    print(key, len(rows), sum(r["layers"] for r in rows), sum(bool(r["drift"]) for r in rows))
    for metric in ("F0/peer", "F1/F0", "F1b/F1a", "F2/F1", "N/peer", "R53/N"):
        print(metric, geometric_mean(r["last"][metric] for r in rows))
triples = []
for row in isolation.evaluate(root, ref=ref)["rows"]:
    clean = row["clean_matches"]
    label = next(k for k in row["arms"] if all(k in choices for choices in clean.values()))
    budget = row["arms"][label]
    triples.append((budget["construction"]["ratio"], budget["F1b/F1a"], budget["selection"]["ratio"]))
    print(row["key"], label, triples[-1])
print(list(map(geometric_mean, zip(*triples))))
PY
```

## Last-reader control

Use one idle GPU, the native test build and a fresh absolute output.
The test needs the selected SM90a toolkit, CUTLASS and Compute Sanitizer.
Allow twenty minutes. The driver recompiles temporary executables and
writes the record before checking detector results. A native finding must
produce nonzero exits from both the driver and the offline reader. The
negative control must report only an early credit, with intact data.

```bash
exp=reports/m5.3.1/experiments
ctest --test-dir build/tests/lib -R '^test_page_reuse$' --output-on-failure
bash "$exp/page_reuse/run.sh" --out "$LAB/page-reuse.json.xz"
bash "$exp/verify.sh" --page-reuse "$(git rev-parse HEAD)" --results "$LAB/page-reuse.json.xz"
```

The first racecheck launch has one page and no preissue. The full
racecheck repeats all 24 launches. The ordinary store and serial init
controls are diagnostic and never participate in timing or selection.

### Staged G0 refusal and partial regression

This packet is an exploratory reconstruction of 8f61210 with the
951b7f1 staging driver. Reassemble outside the repository. The index
stores a SHA-256 per file and a relative path to one physical copy.
Reassembly only copies existing bytes. It never runs a reducer.
Invoke the authoritative verifier separately. Both gates must reject
this specific packet. To collect a new packet follow the native run
and archive instructions above. Do not add missing logs from another
revision. The partial regression files are a separate diagnostic.

```bash
set -euo pipefail
exp=reports/m5.3.1/experiments
res=reports/m5.3.1/results
scratch=$(mktemp -d)
python -O "$exp/reassemble.py" --index "$res/staged-8f61210/members.json" --out "$scratch/g0"
for gate in G0 G1; do
  status=0
  bash "$exp/verify.sh" --gate "$gate" --results "$scratch/g0" 2>"$scratch/$gate" || status=$?
  test "$status" = 2
done
grep -F 'rejected: missing admission nodes in 115 points' "$scratch/G0"
grep -Fx 'rejected: missing suites regression, holdout' "$scratch/G1"
PYTHONPATH="$exp:$PWD/bench:$PWD/tests" python -O - "$res" <<'PY'
import sys
from pathlib import Path
from statistics import geometric_mean
from archive import strict
from attribution import summarize
from matrix import PARTIAL_REGRESSION
from release import aggregate, regression_shard
root = Path(sys.argv[1])
study = summarize(root / "mechanisms-8f61210", "mechanisms")
regular = study["rows"]
stable = [r for r in regular if not r["drift"]]
matched = [r for r in stable if all(a["equal"] for a in r["allocations"].values())]
for rows in (regular, stable, matched, study["bridges"]):
    print(len(rows), sum(r["layers"] for r in rows),
          {k: geometric_mean(r["last"][k] for r in rows) for k in rows[0]["last"]})
print(study["estimates"]["all"])
rows = []
for w in PARTIAL_REGRESSION:
    rows.extend(regression_shard(root / ("regression-" + w + "-8f61210"), w)["rows"])
history = strict((root / "history/preflight.json").read_bytes())["regressions52"]
keys = {(x["workload"], x["route"], int(x["batch"])) for x in history}
losses = {tuple(r["key"]) for r in rows if r["last"]["regression"]}
print(len(rows), len(losses), len(keys & losses), sorted(losses - keys))
for label, group in aggregate(rows).items():
    print(label, group["regressions"], group["metrics"]["R53/N"], group["metrics"]["N/peer"]["last"])
PY
```

### Release worker lifetime

For release runs keep all admitted methods. The TensorRT-LLM worker
spans exactly one group, including all of its graph and drift checks.
The next key will start a new process even if the preceding key was
successful. The same rule applies in holdout. Account for this loading
overhead outside the timed graphs. Recreate failed shards from the
beginning in a new directory. Keep their original failure records.

To inspect the earlier allocation failure and page control offline,
run these commands from the repository root.

```bash
exp=reports/m5.3.1/experiments
res=reports/m5.3.1/results
python - "$res/W4-oom-8f61210.json.xz" <<'PY'
import json, lzma, sys
with lzma.open(sys.argv[1]) as stream:
    point = json.load(stream)
session = point["groups"]["release"]
print(point["command"], point["key"], session["worker_pids"])
for method, row in session["attempts"][-1]["results"].items():
    print(method, row["error"].splitlines()[0])
PY
log=$(mktemp)
status=0
bash "$exp/verify.sh" --page-reuse 907f33465945d9297b14f2f1ef8c19896b0780de \
  --results "$res/page-reuse-907f334.json.xz" 2>"$log" || status=$?
test "$status" = 2 && grep -Fx 'rejected: native page reuse detector failures' "$log"
```

## Page retirement across detector versions

Use the native c269e11 checkout and interpreter. Point `exp` at an
absolute path to this report's experiments directory. The recorded
collector ran outside the clean native tree. Its content digest is
part of the packet. The reader imports the checked-in copy.
Use a fresh external directory, at least 1 GiB of scratch space,
CUDA 12.8, one idle SM90a device and four Compute Sanitizer executables.
The observed duration was about 11 minutes. Each detector has a
five-minute deadline. The entire comparison has a 40-minute limit.

The system executable was 2025.1.0.0. The other three came from the
Linux x86-64 `cuda_sanitizer_api` components of NVIDIA redistributable
releases 12.9.1, 13.0.3 and 13.5.1. Extract only those components
outside the installation. Verify each tarball against the release
record before extraction. Do not change the toolchain or loader path.
The source of the component records is
`https://developer.download.nvidia.com/compute/cuda/redist/redistrib_<release>.json`.

| Component version | SHA-256 of tar.xz |
|---|---|
| 12.9.79 | e23aad21132ff58b92a22aad372a7048793400b79c625665d325d4ecec6979bf |
| 13.0.85 | 8eeba425f66fdd17e78d0dff49baa8b3e4599fc0579984eab7ad9c486a95ebf2 |
| 13.5.76 | 4309177d99a9a925e7b759a2f17b965e701c44c249f2a48b3bdebac416f143b1 |

Run from the native repository root. Use component directories after
stripping their outermost archive directory. The guard preserves the
child's exit status. Inspect any other failure before proceeding.
Never use the expected nonzero exit as a safety pass.

```bash
set -euo pipefail
export JQ_NATIVE_ROOT="$PWD"
test "$(git rev-parse HEAD)" = c269e11cea11b5254473531e53e5694fe954c48d
test -z "$(git status --porcelain)"
: "${exp:?absolute experiments path}" "${LAB:?external scratch root}" "${gpu:?device index}"
: "${TOOLS:?external tool root}"
mkdir "$LAB/retirement"
export TMPDIR="$LAB/retirement"
base=$TMPDIR/retirement.json
tools=(/usr/local/cuda/compute-sanitizer/compute-sanitizer)
for v in 12.9.1 13.0.3 13.5.1; do
  tools+=("$TOOLS/$v/compute-sanitizer/compute-sanitizer")
done
rc=0
python bench/jqbench/guard.py --gpu "$gpu" --wait 10800 --slack-mib 192 \
  --out "$base.guard.gz" -- bash "$exp/retirement/run.sh" \
  --out "$base.xz" --tools "${tools[@]}" || rc=$?
test "$rc" = 1 && test -s "$base.xz"
```

Read the committed logs from this repository. For a new observation
substitute the external `$base.xz` above. The two input files differ
only in their final suffix. The operator that checks the archive
returns 2 on the original native failures.

```bash
set -euo pipefail
exp=reports/m5.3.1/experiments
p=reports/m5.3.1/results/retirement-c269e11.json.xz
export PYTHONPATH="$PWD/$exp:$PWD/bench:$PWD/tests"
rc=0
log=$(mktemp)
bash "$exp/verify.sh" --retirement c269e11cea11b5254473531e53e5694fe954c48d \
  --results "$p" 2>"$log" || rc=$?
test "$rc" = 2
grep -Fx 'rejected: native retirement detector failures' "$log"
```

**Supplementary instruction check.** The four cuobjdump listings
were captured while the tests were running. To collect equivalent
listings, inspect `$TMPDIR/tmp*/{queue,first,last,lanes}/test` after
all four images have been linked and before the collector removes
its temporary directory. Record `sha256sum` and `cuobjdump -sass`
on each image. The following independent check of the retained
listings associates them with the binary digests and looks up each
reported program counter. The 12.8 opcode spellings and mangled
function names here are specific to this diagnostic build.

```bash
python -O - "$p" <<'PY'
import json, lzma, re, sys
from pathlib import Path
from archive import strict
from evidence import require
p = Path(sys.argv[1])
doc = strict(lzma.decompress(p.read_bytes()))
packet = strict(lzma.decompress(p.with_suffix(".sass.xz").read_bytes()))
require(packet["stamp"] == doc["stamp"], "disassembly origin")
print(packet["version"])
for name, image in packet["listing"].items():
    saved = doc["images"][name]
    require(image["sha256"] == saved["sha256"] and
            image["command"] == ["cuobjdump", "-sass", saved["command"][-1]],
            "disassembly binary")
    for func in image["output"].split("Function : ")[1:]:
        print(name, func.splitlines()[0])
        insn = {int(pc, 16): text.strip()
                for pc, text in re.findall(r"/\*([0-9a-f]+)\*/\s+([^;\n]+);", func)}
        if name == "queue":
            if "ILb0E" not in func.splitlines()[0]:
                continue
            for version, tool in doc["tools"].items():
                record = tool["runs"][4]
                ops = re.findall(r"(Read|Write) access at .*?\+0x([a-f0-9]+) in ready.cuh", record["output"])
                for kind, pc in ops:
                    require(insn[int(pc, 16)].startswith("LDS" if kind == "Read" else "STS"),
                            "FIFO site")
                print(version, ops)
            for pc, op in insn.items():
                if op.startswith(("ATOM.", "MEMBAR.", "ST.E.")):
                    print(hex(pc), op)
        else:
            for pc, op in insn.items():
                if "ARRIVE.TRANS64.ART0" in op:
                    print(hex(pc), op)
            groups = next((i for i in (1, 2) if f"ILj2ELj{i}E" in func.splitlines()[0]), None)
            if groups is not None:
                j = ("first", "last", "lanes").index(name)
                record = doc["tools"]["2026.4.0.0"]["runs"][-6+2*j+groups-1]
                ops = re.findall(r"(Read|Write) Thread .*?\+0x([a-f0-9]+) in ", record["output"])
                for kind, pc in set(ops):
                    require(insn[int(pc, 16)].startswith("LDS" if kind == "Read" else "LDGSTS"),
                            "refill site")
                print("refill", len(ops), sorted(set(ops)))
PY
```

## Standalone projection controls

Run `pytest -q tests/python/test_projection_stream.py` with the built
native package and the repository's bench import path. Use the
six `distribution/run.sh` invocations above in a fresh lab after collecting
their smoke and mechanism parents at seed 919. Select the same UUID as
each parent and use one clean checkout for both the collector and
native package. Each case checks the two full-K projections and the
connected computation. The population sweep contains 13 menu entries
in each direction, including `L0-single` and `L0-budget`. The latter two
launch the same standalone image with different dynamic allocations.
Compare the two-frame allocation with `L0` at the same grid and then
compare `L0` with `L1` for the grid cap. The shorter independent hot
width sweep retains its original menu. Keep those two studies separate.

The collector checks the kernel multiset per captured layer, both
directions and any retry. It injects missing evidence, an aliased
instruction body, an incorrect allocation, a missing layer and a
wrong dynamic launch size in addition to the prior faults. Run the
G0 archive and verification commands above for the complete packet.
Earlier distribution records lack these standalone launches.

## Monitor cleanup

Use Linux with procfs and PID descriptors. Run
`PYTHONPATH=bench pytest -q tests/python/test_guard.py` for the six host
cases. The monitor starts a dedicated session and rejects a launcher
that returns while a member of its session is still live. Descendants
may form separate process groups inside that session. Allow 15 seconds
for graceful cancellation and up to five more seconds for forced
termination. A rejection remains excluded. Do not append to or reuse
the rejected experiment directory. The historical windows use the
original script hash pinned to their acquisition commits.

## Cutoff packet

The extension under `results/calls-951b7f1/supplement` contains completed
parts of the same study. The full comparison has no passing gate.
Run the following from the repository root for the archived measurements.
The command verifies the worker records, population parent links, physical
orders, capture windows for the listed diagnostics and both width sweeps.
The detector summary reports findings. It is excluded from the passing
test counts. The separate guard interruption records indicate excluded
acquisition attempts.

```bash
exp=reports/m5.3.1/experiments
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/$exp"
python -O - <<'PY'
from pathlib import Path
import lzma
from archive import strict
from barriers.check import read as detectors
from bundle import read
from distribution.check import CASES
from evidence import require
from event_codec import decode
from monitors import validate
from order import streams
from protocols import workers
import clock_index, gates, isolation, projection_check

rev = "951b7f1f522e2fac388a6ac9040f56092b2a0388"
root = Path("reports/m5.3.1/results/calls-951b7f1")
supp = root / "supplement"
def doc(path):
    return strict(lzma.decompress(path.read_bytes()))

logs = doc(supp / "windows.json.xz")
captures = set()
points = {}
for suite in ("mechanisms", "smoke"):
    points.update(isolation.points(root, suite, captures))
require({p["commit"] for p in points.values()} == {rev}, "wrong parent revision")
def window(name, stamps):
    return validate(logs["windows"][name], stamps, slack_mib=64)

workers(supp / "workers", rev)
records = [strict(v) for v in read(supp / "workers").values()]
window("workers", [v["stamp"] for v in records])
for r in records:
    print(r["w"], r["arm"], r["counts"])
for name, rows in logs["isolated"].items():
    if name.startswith("workers-"):
        validate(rows, [], slack_mib=64, rejected=True)
for name, rows in logs["qualification"].items():
    if name != "peers-interrupted":
        validate(rows, [], slack_mib=80, rejected=True)
for rows in (logs["qualification"]["peers-interrupted"],
             logs["windows"]["typed"], logs["windows"]["order-W3"]):
    require(rows[-1]["stage"] == "rejected" and
            rows[-1]["reason"] == "monitor interrupted", "interrupted capture")
print(detectors(supp / "detectors.json.xz", rev))
rows = gates.populations(supp / "distribution.jsonl.xz", points, CASES)
with lzma.open(supp / "distribution.jsonl.xz") as f:
    for i, line in enumerate(f):
        window(f"dist-{i}", [decode(line)["stamp"]])
print("population", len(rows), sum(r["layers"] for r in rows),
      [r["attempts"][-1]["drift"] for r in rows])
for k, row in zip(clock_index.CASES, doc(root / "physical.json.xz") +
                  doc(supp / "additional.json.xz"), strict=True):
    check = gates.check_physical(row, k, points[k])
    window(f"clocks-{clock_index.CASES.index(k)}", [a["stamp"] for a in row["arms"]])
    print("clock", check)
for w in ("W1", "W2", "W4", "W5"):
    entries = doc(supp / f"order-{w}.json.xz")
    rows = [streams.compare(r, points[k]) for k, r in
            zip(streams.keys(w), entries, strict=True)]
    window("order-" + w, [r["stamp"] for r in entries
                          if tuple(r["stamp"]["key"]) not in clock_index.CASES])
    print(w, len(rows), sum(r["layers"] for r in rows),
          [sum(r["pairs"][j]["exact"] for r in rows) for j in (0, 1)])
for w in ("W4", "W5"):
    path = supp / f"{w}.jsonl.xz"
    rows = projection_check.verify(path, w, dot=True, revision=rev, complete=True)
    with lzma.open(path) as records:
        window("dense-" + w, [decode(line)["stamp"] for line in records])
    print(w, len(rows), sorted({r["m"] for r in rows if len(r["attempts"]) == 2}),
          sum(bool(r["drift"]) for r in rows))
PY
sha=951b7f1f522e2fac388a6ac9040f56092b2a0388
res=reports/m5.3.1/results/calls-951b7f1/supplement
status=0
log=$(mktemp)
bash "$exp/verify.sh" --detectors "$sha" --results "$res/detectors.json.xz" 2>"$log" || status=$?
test "$status" = 2 && grep -Fx 'rejected: native sanitizer failures' "$log"
```

To repackage those closed subsets from the original lab layout, use
the 951b7f1 measurement checkout, its native interpreter and an empty
external destination. The clock, order, distribution, worker, barrier
and hot projection drivers above define the original inputs. The
isolated monitor windows are records of historical interruptions. A
new experiment has its own admission and supervision outcomes.

```bash
exp=reports/m5.3.1/experiments
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/$exp"
out=$(mktemp -d)
python -O - "$LAB" "$out" <<'PY'
import gzip,lzma,sys
from pathlib import Path
from archive import serial, strict, write_once
from event_codec import pack
from projection_check import ROWS, verify
from bundle import pack as bundle
from protocols import workers
from order.streams import extract
import gates,clock_index
from barriers.check import read
lab,out=map(Path,sys.argv[1:])
revision=(lab/'built').read_text().strip()
workers(lab/'claims',revision)
bundle(lab/'claims',out/'workers')
workers(out/'workers',revision)
print("workers checked")
write_once(out/'detectors.json.xz',(lab/'detectors.json.xz').read_bytes())
print("detectors",read(out/'detectors.json.xz',revision))
for w in ('W4','W5'):
 raw=b''.join(gzip.decompress((lab/f"dense-{w}"/f"rows-{m}.jsonl.gz").read_bytes()) for m in ROWS)
 file=out/f"{w}.jsonl.xz"
 write_once(file,pack(raw))
 points=verify(file,w,dot=True,revision=revision,complete=True)
 print(w,len(points),sum(len(r["attempts"])>1 for r in points))
gates.pack_populations(lab,out/'distribution.jsonl.xz',gates.distribution.CASES)
extra=[gates.physical(lab,k) for k in clock_index.CASES if k not in gates.SMOKE]
write_once(out/'additional.json.xz',lzma.compress(serial(extra)))
for w in ('W1','W2','W4','W5'):
 extract(lab,out/f"order-{w}.json.xz",w)
 print(w,'stream extracted')
PY
```

The windows file uses XZ-compressed canonical JSON. Each value is the
complete list of JSON records decoded from a gzip stream. The `windows`
map uses guard job stems at 951b7f1. The `isolated` map uses the original
quarantine directory names at that revision. The `qualification` map
uses f2db639 peer quarantine names plus the final `peers-interrupted`
capture. There are 38, five and four entries respectively. Only the
completed studies have corresponding measurement records. No new
numbers can be inferred from a rejected or interrupted guard window.
