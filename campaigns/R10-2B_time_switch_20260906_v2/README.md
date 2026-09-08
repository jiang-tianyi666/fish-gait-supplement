# R10-2B same-speed neighbourhood campaign

Four intermittent gaits at f = 1.8 / 2.1 / 2.4 / 3.0 Hz placed in one mean-speed
neighbourhood (≈0.25 m/s), n = 5 repeats each, run in five interleaved rounds.
Acquisition was blind (`--acquire-only`): the operator saw neither speed,
closure nor CoT. Cycle closure is applied afterwards as a sensitivity cut.
Results: Extended Material, Sec. S12 and Fig. S13; letter Sec. IV-D.

```text
configs/       set-points of the pilots and of the interleaved formal queue
experiments/   r10_2b_time_switch_pilot*_20260906/  pilots that placed the set-points
               r10_2b_time_switch_formal_20260906/  the 20 formal runs (5 per gait)
                 raw_data/*.npz        raw records
                 summary.csv           on-site acquisition log, per-cycle metrics
                 planned_runs.csv      the interleaved schedule
                 analysis/formal_cycle2_runs.csv          on-site reduction, per run
                 analysis/formal_cycle2_runs_unified.csv  the letter's convention, per run
scripts/       acquisition controller (run_multicycle_strategy_compare.py)
```

The measured cycle is cycle 2 (cycle 1 absorbs the start-up switch).

**Two reduction conventions.** `summary.csv` and `formal_cycle2_runs.csv`
are the on-site reduction (distance from `∫|fd_speed|dt`). Every number in the
letter, the Extended Material and the author's response is regenerated from the
raw records by `experiment/scripts/rebuttal_tables.py` (table A) and
`experiment/scripts/make_r102b_result_figure.py` under the repository's unified
convention (net axial travel from `position_world`, raw power); that script also
writes `formal_cycle2_runs_unified.csv`. The two conventions differ by a few
percent in absolute CoT and give the same ordering (2.4 Hz lowest).

The pilot and formal runs together are also the steady-state protocol costed in
Extended Material Sec. S14 (29 runs for four operating points).
