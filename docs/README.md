# Documentation index

Start with the [README](../README.md), then [COMMANDS.md](../COMMANDS.md) for every command and [EXPERIMENTS.md](EXPERIMENTS.md) for the experiment map.

| File | What it is | Current? |
|---|---|---|
| [CODE_STRUCTURE.md](CODE_STRUCTURE.md) | the library module by module along the request path, every script grouped by stage, configs, tests | yes |
| [EXPERIMENTS.md](EXPERIMENTS.md) | structure (baselines → improvements) → configs, scripts, results, status | yes |
| [BRANCH_SUMMARY.md](BRANCH_SUMMARY.md) | which branch and author each file came from | yes |
| [MERGE_PLAN.md](MERGE_PLAN.md) | how the branches were merged into `gpu-pipeline`, step by step, with the changes from the plan | yes |
| [H200_JOBS.MD](H200_JOBS.MD) | running `jobs/run_all.sh` on the shared H200 | yes (GPU runs) |
| [L4_SWEEP_COMMANDS.md](L4_SWEEP_COMMANDS.md) | the judge sweep on a GCP L4 and an H200, by hand | yes (GPU runs) |
| [H200.MD](H200.MD) | first H200 benchmark (encoder and search on the GPU, no judge) | historical |
| [warm_cache_and_capacity.md](warm_cache_and_capacity.md) | laptop results for checks, cache space and end to end (2026-12-12), from `warm-cache-ablation` | historical; numbers reproduced by W6 and C2 |
| [status_2026-12-12.md](status_2026-12-12.md) | team status note from 2026-12-12 | historical |
| [safecache_architecture_draft.pptx](safecache_architecture_draft.pptx), [build_architecture_slides.py](build_architecture_slides.py) | architecture slides (the design write-up PDF is not in the public copy) | historical |
| [archive/](archive/) | project proposal (the midpoint presentation is not in the public copy) | historical |
| [../DESIGN.MD](../DESIGN.MD) | original design notes (early build) | historical |
| [../h200/README.md](../h200/README.md) | the cold-cache job on the H200 | yes |
