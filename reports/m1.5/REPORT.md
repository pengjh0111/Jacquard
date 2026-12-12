# M1.5 Report

## Deviations

| # | Prompt section | What differs | Why | Where | Decision |
|---|---|---|---|---|---|
| 1 | 2.2, 11.2 | Captured both files at clean 40cfd71 before step 1 using the exact script subsequently committed in step 2. Moved the old build aside. Committed the records in step 3. | Preserve the original HEAD and the required commit order. Shell execution rejects recursive force deletion. | reports/m1 | none |
| 2 | 7.3 | Paths and inline JSON objects share one reader. | Preserve the required M1 round trip. | python/jacquard/spec.py | D1 |
