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
python -m pip install -r field_detection/requirements.txt
python -m py_compile rice_common.py prepare_data.py train.py evaluate.py predict.py
python -m py_compile field_detection/prepare_data.py field_detection/train.py field_detection/predict.py
```

The datasets are not stored in this repository. See the README and
[`NOTICE.md`](NOTICE.md) for dataset citations and the expected local layouts.
Do not commit raw datasets, generated caches, model weights, or the contents of
`dist/`.

## License of contributions

By submitting a contribution, you agree that it may be distributed under the
same license as this project: the **GNU Affero General Public License v3.0 or
later** (see [`LICENSE.md`](LICENSE.md)). You retain copyright in your
contribution. Do not submit third-party material unless its license is
compatible with this project and you provide the required attribution.

Third-party datasets and their derived images remain under their own licenses.
The project uses Ultralytics YOLO (AGPL-3.0) for the field detector; keep the
AGPL obligations in mind when changing or redistributing that component.
