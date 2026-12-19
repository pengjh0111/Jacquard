# Schedule inputs

Run `PYTHONPATH=bench python bench/schedules/generate.py` at the
repository root. Each workload has an internal and an external v2
patch for comparison. Both hold the activation strategy and register
mode fixed. The external patch also enables migration. These examples
are controls and have no tuning or performance claim. Each applies
across the full batch range. E1 acceptance uses the default chooser.
