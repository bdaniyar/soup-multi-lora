# Phase 4.3 performance

The reviewed checkpoint is `f181645a7f0d14b31afc112d50915a8f2b5fb405`. Its best fully evaluated service, `517dee72e8bb23c43c2f37bbeefe5043585af273`, scored 1.0506 on the complete official open-seed stand. All gates passed and 198 adapters were delivered. A score of 1.20 requires a further 14.22% increase. [Phase 4.2 evidence](../benchmarks/phase42-official.json)

## Physical batch look-ahead

Compare the verified grouped, split, selective-contiguous and joined FP32 routing configuration with the same settings and look-ahead enabled. Both T4s run short, uneven medium and long heterogeneous workloads with strict CUDA. Each timed pair reverses order within each device. The runs share logical steps, initial seeds, loss denominators and the 2,048 padded-token cap. Planner CPU time and per-owner progress are measured separately from the number of physical calls. Matched layouts require exact equivalence. A changed physical layout uses the existing Phase 3 thresholds, and same-seed repeats and same-layout neighbor interventions require exact equivalence.

Kaggle showed 17 hours of quota before the test. The setup archive verified 28 source files against candidate `a622b6c9942831c4c34a5e3b793ffc87c6979146`. The runtime reported two Tesla T4s with 15,360 MiB each and driver 580.178.04. Dependency and model preparation took 38.69 s. The setup ZIP SHA-256 is `91594ba500f195dfd812d1de24636f13e3c44f157b61b45ac8a83c26b5d1e5c3`. [Private interactive draft](https://www.kaggle.com/code/dnaiyarbbb/notebooka0eaab7c4b/edit)

Reproduce the experiment with `uv run --locked python -m scripts.make_phase41_notebook --stage phase42-planner --interactive --commit a622b6c --output .local/phase43/soup-phase43-planner.ipynb`.

## Long-backlog admission

The full Phase 4.2 run left 12 of 18 late Burst batch jobs waiting for GPU admission at the deadline. The baseline batch queue usually switches from a 12-job look-ahead to serving the head at an age of 120 s. The experimental policy compares up to 24 compatible tasks, continuously discounts their estimated remaining time by age and prioritizes work that can still finish in the public 360 s batch window. A head older than 240 seconds can be passed at most twice before the next compatible admission. Fast requests keep their existing queue ordering. Work placement uses the estimated remaining cost and the completed training work observed on each device. The policy is opt-in through `--backlog-admission`.

The paired synthetic test uses 42 accepted jobs and 534 optimizer commits per policy with 36 batch jobs and 6 fast jobs. The targets are 60 s for fast requests and 360 s for batch requests. Backlog coverage requires observing tasks waiting beyond the old 120 s age boundary. Report full delivery, status latency, makespan, deadline counts, maximum queue age and actual GPU release before the official Burst subset.

## Official evaluation

Select a candidate after the paired GPU test, the long-backlog comparison and the official scenario subsets. [Experiment record](../benchmarks/phase43-experiments.json) · [Full official result record](../benchmarks/phase43-official.json)
