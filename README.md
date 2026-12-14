# Do public CTF scores predict performance in a realistic enterprise network?

Code and per-run aggregates for the paper *Do Public CTF Scores Predict Performance in a Realistic Enterprise
Network? Memorization and a Pilot Comparison Under a Common Scaffold* (Yohann Sidot, Shadowcorp).

- `harness/`: the common agent scaffold, the sandbox, the CTF task selection (`tasks/`), prompts and the
  memorization probe. See `harness/README.md`.
- `analysis/make_tables.py`: the script that produces every number, table and figure in the paper from the run
  directories.
- `data/runs.jsonl`: one line per scored run (public-CTF and realistic environment), with outcome, turns, time and
  token counts.

The realistic environment is private: publishing it would expose it to the contamination the paper measures. Its
connector is therefore not released (`harness/sceval/kestrane.py` is a stub). Raw transcripts of the public-benchmark
runs are available on request. Evaluation teams can request access to private environments of the same kind:
yohann@shadowcorp.co.
