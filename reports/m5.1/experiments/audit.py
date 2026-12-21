"""Print the source and history checks from a clean M5.1 code worktree."""

import argparse
import os
import subprocess
from pathlib import Path


def section(n, title):
    print(f"\n### {n}. {title}\n")


def transcript(script, optional=False):
    print("```console")
    for cmd in script.strip().splitlines():
        print("$", cmd)
        if cmd.startswith("X="):
            os.environ["X"] = cmd[3:-1]
            continue
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=False)
        if r.returncode != 0 and (not optional or r.returncode != 1):
            raise RuntimeError(f"{cmd} failed with {r.returncode}, {r.stderr}")
        print(r.stdout, end="")
    print("```\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    os.environ["JQ_PLAN"] = str(args.plan)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert not subprocess.check_output(["git", "status", "--porcelain"])
    assert (args.results / "check.log").read_text().splitlines()[0] == revision
    os.environ["JQ_RESULTS"] = str(args.results)
    section(1, "Guide identity")
    transcript("cmp AGENTS.md CLAUDE.md\ngrep -A2 'A register mode may' AGENTS.md")
    print("The guides compare equal. Rule 15 includes all three added lines.")
    section(2, "History through the measured revision")
    transcript(
        """git log --reverse --format='%h %an <%ae> | %cn <%ce> | %s' c24225e..HEAD
git log --format='%B' c24225e..HEAD | grep -i '^Co-authored-by:'
git log --format='%s' c24225e..HEAD | grep -vE '^\\[[a-z]+\\] [^.]+'""",
        True,
    )
    print(
        "Both identity columns match the owner of c24225e. Both filters are empty. The enclosing report commit necessarily follows this transcript."
    )
    section(3, "Per-commit gates")
    transcript("git log --reverse --format='%h %b' c24225e..HEAD | grep -v '^$'")
    print(
        "The [commit ledger](#commits) includes the early gates and the enclosing report. The final source gate starts with the measured revision in [check.log](check.log)."
    )
    section(4, "Device constants")
    transcript(
        r"""git grep -nEi '\b(132|228|232448|65536|2619|1980|1830|3350|2039|3000|2[.]63e12|3[.]35e12|3[.]0e12)\b' -- compiler lib python runtime bench tests/lib tests/python tests/e2e ':!*.json' ':!*.csv'"""
    )
    print(
        "The two Specs.cpp expressions convert to Q16 and the two sigma tests supply Q16 unity. The 132-word mode array is a four-word header and two 64-entry banks indexed by variant code in test_expert. Synthetic target documents, calibration records and lit fixtures are data inputs."
    )
    section(5, "Warp indexing")
    transcript(r"""git grep -nE '(if|while) *\(.*(\b(warp|warpId|wg|groupId|warpgroup|warpGroup|group|wid)\b|threadIdx.x */ *(32|128|warpSize))|\b(warp|warpId|wg|groupId|warpgroup|warpGroup|wid) *(==|!=|<|>|\?)|threadIdx.x */ *(32|128)' -- compiler/lib/Emit lib/jq
git grep -nE 'streamCaps\[group\]|groupMask&=|auto mask=rt' -- compiler/lib/Emit/WorkerLoop.h""")
    print(
        "ObjectEmitter reads a layout attribute. Debug and trace emit the current warp number. Bootstrap adds only the preceding warps' partial sums. The first warp finishes the CTA reduction of controller candidates. WorkerLoop looks up the cap and intersects the warp masks of a collective. Fragment supply elects the leading warp inside one selected item. None of these tests selects a job kind by warp number."
    )
    section(6, "Prices, probes and policy")
    transcript(
        r"""git grep -nE 'CostModel::read|jq\.(calibration|policy|probes)"' -- compiler/lib"""
    )
    print(
        "AttachSpecs stages YAML and paths. ChooseCapabilities is the only pass that consumes the policy values, requests CostModel::read and interprets register admissibility. The driver assembles the probes and checks the final cubin. The other passes lower the selected values."
    )
    section(7, "One device scheduler")
    transcript(
        r"""git grep -nE '(struct (Bootstrap|Controller|LocalSet)|[[:space:]](create|select|decide|issue|build)\()' -- lib/jq/l2/ctrl lib/jq/l1
git grep -nE '^def (bootstrap|select|issue|decide|schedule)\(|^class (Bootstrap|LocalSet|Controller)\b' -- tests python bench""",
        True,
    )
    print(
        "Bootstrap builds prefixes and decodes grants. The controller decides by CTA. Dispatch calls issue and LocalSet, then the executor uses the bounded queues. The property checks inspect device outputs. RuntimeTables estimates demand without reconstructing ownership."
    )
    section(8, "Page loop")
    transcript(
        r"""nl -ba lib/jq/l2/mma/fragment.cuh | sed -n '109,147p'
grep '^Interval ' "$JQ_RESULTS/E6/loops.sass"
grep -Ec '\b(ATOM|REDG|CALL|STG|LDG)(\.| )' "$JQ_RESULTS/E6/loops.sass" """,
        True,
    )
    print("""[Instruction listing](experiments/E6/loops.sass) from the external W1 production cubin. [Extraction](experiments/E6/sass.py) finds the innermost backward branch enclosing each nonzero wait. A branch interval may contain code from alternate control-flow paths. Other entries and instrumented builds have not been individually disassembled.

| Lines | Operation in §5.4 |
|---|---|
| 109–113 | Assert depth, elect supplier, zero accumulators and fence once |
| 114–116 | Self supply fills remaining initial slots |
| 117–118 | Iterate relative page coordinates without unrolling |
| 119–121 | Start a local clock sample only for trace |
| 122 | Wait for combined full at the current parity |
| 123–128 | Accumulate local first and total waits in trace |
| 129–130 | Address weight and activation panels |
| 131 | Fence shared memory across the async proxy |
| 132 | Select the compile-time operand order and issue WGMMA. mma_step.cuh line 62 commits |
| 133–134 | Bound outstanding groups and fence the accumulator |
| 135–136 | Retire a consumed slot with one leader per warp |
| 137–141 | Refill in self mode after the empty phase, with a bounds check on the next page |
| 142–147 | Drain and retire the final slots |

Refill at lines 89–91 issues only the operand transfers at lines 36–48. Gather can read token indices to address input data. The inner loop has no scheduler read, queue, selection or lock. Dispatch checks global completion only after the local lease set and frame ring are empty (dispatch.cuh lines 161–169).""")
    section(9, "Retirement checks")
    transcript(
        r"""X='--exclude-dir=reports --exclude-dir=plan --exclude-dir=third_party --exclude-dir=build --exclude-dir=.git'
grep -rnE $X 'WorkKind::(wload|aload|permute)|\b(wload|aload)\b|Operands<|struct Window|\bhelp\(\)|ChainJob' .
grep -rnE $X 'permuteDone|packedMap|Strategy::permute' .
grep -nE '\bdouble\b' lib/jq/l2/ctrl/*.cuh
grep -nE 'unsigned long long' lib/jq/l2/ctrl/bootstrap.cuh
grep -nE '\bunion\b' compiler/lib/Emit/WorkerLoop.h""",
        True,
    )
    print(
        "P7 Window is an L2 retention probe argument. D12 kept parallel packing. The optional second grep finds the tensor map binding, its storage, the dense input lookup and the expert test binding. The only union overlaps the controller with expert state. The opening has independent storage. WP11 removed the unused pool header and its test."
    )
    section(10, "Schema and actual values")
    transcript(
        "grep -nE 'def test_schedule_fields|compiled = schema|sorted\\(fields' tests/python/test_schedule.py"
    )
    print(
        "test_schedule_fields compares every documented path with --print-schedule-schema. The [field table](experiments/E6/results.md#field-coverage) and [observed values](experiments/coverage.json) show whole-object coverage. Two observed objects need not exercise every possible nested scalar value."
    )
    section(11, "Policy")
    transcript("cat compiler/config/policy.yaml")
    print(
        "timeout_ms and delay_ns control debugging. trace_records caps diagnostics. code_budget bounds estimated instruction bytes. variant_budget bounds the candidate count. uniform_weight, zipf_weight and hot_weight weight the three workload models. No policy key sets a device resource limit or a chosen tile shape."
    )
    section(12, "Decision cross-reference")
    print("""| Prompt clause | Measurement or choice | Decisions |
|---|---|---|
| 3.3 | Route attribution, form and reduction splits | D01, D38 |
| 3.4, 3.6 | Thread layout, prefixes and opening storage | D06, D07, D24 |
| 4.3, 4.4 | Lease minimum and down prefetch | D21, D38, D42 |
| 4.5 | Local set and order | D17, D40 |
| 5.2 | Page size, slot layout and barrier counts | D08, D11, D02 |
| 5.3 | Depth, preissue and number of successors | D09, D10, D24 |
| 5.5 | Supply technique | D13, D26, D43 |
| 5.6 | Item priority and idle polling | D29, D38, D40, D42 |
| 5.7 | Combine placement | D04 |
| 6.2 | Token position, width and both sharing forms | D03, D14, D16, D30, D31, D37, D43 |
| 6.3 | Group count and modes | D15, D29, D37, D43 |
| 6.4 | Pack crossover | D12, D19, D43 |
| 7.2 | Controller representation and settings | D23, D27, D38, D39, D42 |
| 9.1 | Search | D34, D36 |
| 9.2 | Probe cache | D32 |
| 11.1 | Timestamps | D07 |
| 14.2 | Eight provisional choices | D08–D15 |
| Unmarked implementation details | Probe attribution, intermediate cutover, trace, issue evidence, register liveness, receipts, table encoding, service samples and test instrumentation | D05, D18, D20, D22, D25, D28, D33, D35, D41 |

The Where lines identify unmarked subchoices within those entries.""")
    section(13, "Scope of deviations")
    print(
        "The [final exceptions](#final-exceptions) supersede the status of intermediate experiments. Source, tests and experiment coverage were checked against the issue ledger. Completeness beyond those checks remains unconfirmed."
    )
    section(14, "Reproduction")
    print(
        "See [reproduction](#reproduction) for each revision and command. The joins check clean stamps, identical seeds, the device UUID, matching layers and compulsory traffic. Timing tables can be regenerated from the archived inputs. New runs will include hardware variation."
    )
    section(15, "Boundary")
    transcript(r"""git grep -nEi '\b(ep|expert.parallel(ism)?|nccl|nvshmem|all.to.all)\b' -- compiler lib python runtime bench ':!*.json'
grep -nE 'void build\(|Lease create\(' lib/jq/l2/ctrl/bootstrap.cuh""")
    print(
        "The three importer matches refer to the PyTorch ExportedProgram. The sole lease decoder uses the prefixes built from routeCounts. No inter-device path was found."
    )
    section(16, "Plans")
    transcript("""git diff --exit-code c24225e HEAD -- 'docs/plan/*_v3.md' 'docs/plan/*_v4.md'
cmp "$JQ_PLAN" docs/plan/m5.1_plan.md""")
    print("Both checks returned zero.")
    section(17, "Issue and acceptance ledgers")
    print("See the [15 issues](#prompt-5-issue-ledger) and [§16.2 conclusions](#acceptance).")


if __name__ == "__main__":
    main()
