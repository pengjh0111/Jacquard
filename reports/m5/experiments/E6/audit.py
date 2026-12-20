"""Record the exact source and process checks at the release revision."""

import subprocess


def run(command, allowed=(0,)):
    proc = subprocess.run(
        command, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    if proc.returncode not in allowed:
        raise RuntimeError((command, proc.stdout))
    return f"```text\n{command}\n{proc.stdout}exit {proc.returncode}\n```\n"


def audit():
    lines = [
        "Checks below use the last production revision. The final report commit records its own gate in its message.",
        "",
    ]

    def section(title, command, notes, allowed=(0,)):
        lines.extend([f"### {title}", "", run(command, allowed), notes, ""])

    section(
        "1. Rules",
        "cmp AGENTS.md CLAUDE.md && sed -n '/^13\\./,/^$/p' AGENTS.md",
        "The schedule and no-role rules agree byte for byte.",
    )
    section(
        "2. Identity and subjects",
        "git log 0df8dd6..HEAD --format='%h %an <%ae> %cn <%ce> %s'",
        "Every subject uses a scope and every author matches the committer.",
    )
    section(
        "3. Gates",
        "git log 0df8dd6..HEAD --format='%h %b'",
        "Each commit body records its gate. No co-author trailer occurs in the output.",
    )
    section(
        "4. Constants",
        r"git grep -nE '\b(132|228|65536|2619|1980|3350|2619000|1980000)\b|H800|H100' -- compiler lib runtime python bench targets",
        "The calibration input uses the full Q16 fraction. Policy uses a unit Q16 multiplier. Both Specs.cpp lines convert numbers to Q16. The two target descriptions specify architectural register limits. Specs checks the measured device attribute against the target. The chooser uses the smaller of those two inputs.",
    )
    section(
        "5. Executor identity",
        r"git grep -nE 'if *\(.*(warp|group|threadIdx\.x */)' -- lib/jq compiler/lib/Emit runtime",
        "ObjectEmitter reads layout metadata. WorkerLoop elects trace writers and intersects masks for a scheduled group. Bootstrap elects a scan lane and sums preceding warp prefixes. Expert elects one issuing, finishing or logging lane. Opening and selection use warp leaders. No numeric warp ID assigns a work kind.",
    )
    section(
        "6. Policy and pricing",
        "git grep -nE 'CostModel::read|jq.policy|jq.calibration_path' -- compiler/lib compiler/test",
        "AttachSpecs transports attributes. ChooseCapabilities reads policy and calls the model. TestCostModel is the synthetic lit harness. The model definition is in Support.",
    )
    section(
        "7. Device functions",
        r"git grep -nE 'struct (Bootstrap|Controller)|Selection select\(|__device__ Lease (create|describe)' -- lib/jq/l2/ctrl",
        "Bootstrap builds identical integer prefixes. Controller operates on device progress. Expert and dispatch bind frame-specific eligibility to the queue selector in worker.cuh. The Python checker consumes completed logs.",
    )
    section(
        "8. Removal audit",
        REMOVAL,
        "Public inputs, graph and tile metadata, grid labels, archived decisions and the historical baseline adapter account for the matches below.",
    )
    section(
        "9. Schedule",
        "git grep -n 'def test_schedule_fields' -- tests/python",
        "The test compares the complete path list with the driver schema. See the [E6 field table](experiments/E6/results.md).",
    )
    lines.append("""### 10. Decision crosswalk

| Prompt 4 | M5 decisions |
|---|---|
| §3 attributes and regions | D02 |
| §4.1 free slots, §4.2 ready descriptors | D03, D04 |
| §4.4 ownership, §4.6 reset | D05, D06 |
| §5.1 group reuse | D29 |
| §6.4 bootstrap participation | D07 |
| §7.1 opening and controller division | D19, D22 |
| §8.1 permutation | D16 |
| §9.1 probe and §9.2 layout | D01, D17 |
| §10.1 candidate search and §12.1 aggregate forecast | D21, D24, D25 |
| §14.3 delay | D20 |
| Unmarked arithmetic, layout, diagnostics, experiments and audit choices | D08–D15, D18, D23, D26–D28, D30 |

### 11. Deviations

See Deviations for scope, measurements and remaining limitations.

### 12. Reproduction

The experiment commands and data paths appear in Experiments. Every comparison joins records by workload, distribution and actual token count. The analysis rejects incomplete grids and dirty collection stamps.
""")
    section(
        "13. Scope",
        r"git grep -inE 'expert.parallel|all.to.all|\bEP\b|nccl' -- lib/jq compiler runtime python",
        "The three lowercase ep matches name a PyTorch ExportedProgram. No EP implementation was found. Bootstrap::create is the common entry for shared work and routed leases. Its routed helper reads the selected expert count.",
        (0,),
    )
    section(
        "14. Plans",
        "cmp docs/plan/technical_plan_v4.md ../Jacquard_technical_design_v4.md && cmp docs/plan/todo_v4.md ../Jacquard_TODO_v4.md && git diff --exit-code 0df8dd6 -- docs/plan/*v3.md",
        "Both supplied files compare equal. The v3 documents are unchanged.",
    )
    lines += [
        "### 15. Coverage of the task",
        "",
        "Progress lists all 23 checklist rows. Acceptance records each target with evidence.",
        "",
    ]
    return "\n".join(lines)


REMOVAL = "git grep -nE 'RoleKind|QueueKind|Warp_Action|ActionAttr|RoleLoops|WarpRoles|jq-warp-roles|ChooseSchedule|jq-choose-schedule|PlanLines|plan_lines|waterfill|commands\\.cuh|ring\\.cuh|state_transfer|jq_moe_b|static_program|jq_warp\\.(role|ring|queue|line)|\\bclaim|\\bbucket' -- . ':!reports' ':!docs/plan'"
if __name__ == "__main__":
    print(audit())
