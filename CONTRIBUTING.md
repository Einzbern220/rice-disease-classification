# Contributing

Thanks for your interest in improving this project.

## Ways to contribute

- Open an issue to report a bug, an unclear instruction, or a problem with the
  dataset attribution.
- Open a pull request for code, documentation, tests, or reproducible experiment
  results.
- Keep changes focused and explain what problem they solve.

## Development setup

```bash
python -m pip install -r requirements.txt
python -m py_compile rice_common.py prepare_data.py train.py evaluate.py predict.py
```

The dataset is not stored in this repository. See the README for the expected
`rice_dataset/` layout and the dataset citation. Do not commit the dataset,
generated caches, model weights, or the contents of `dist/`.

## License of contributions

By submitting a contribution, you agree that it may be distributed under the
same license as this project: the **PolyForm Noncommercial License 1.0.0**
(see [`LICENSE.md`](LICENSE.md)). You retain copyright in your contribution.
Do not submit third-party material unless its license is compatible with this
project and you provide the required attribution.

This project is source-available and noncommercial; it is not OSI-approved open
source software.
