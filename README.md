# MAPF-warehouse

How to run simulation?
```bash
uv run python -m main
```

How to run the website?
```bash
uv run python -m web.app
```

Then open http://127.0.0.1:8050/ in a browser.

How to train models?

Configure models, view sizes and number of robots in `src.utils.experiment_runner.py`

then run:
```bash
uv run python -m utils.experiment_runner
```

To compare results configure `src.utils.experiment_plotter.py`

then run:
```bash
uv run python -m utils.experiment_plotter
```

How to run tests?

Install the dev dependencies (pytest) once:
```bash
uv sync
```

Run the whole suite from the repository root:
```bash
uv run pytest
```

Useful variants:
```bash
uv run pytest -m "not slow"                  # skip tests that run the neural network
uv run pytest tests/test_robot_manager.py    # single file
uv run pytest -k cancel                      # tests with "cancel" in the name
```

Most tests use a small 8x8 map and a greedy stand-in for the network, so they
are fast and deterministic. Tests marked `slow` load the model configured in
`src/simulation/config.json` and are skipped if that model file is missing.

Ideas:
Train model on larger amount of robots, after training results might be better.
Fine tuning with another number of robots might be needed.