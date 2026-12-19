# Releasing

How to publish a new version of `lettucedetect` to PyPI. You need write access to this repository
and a PyPI API token for the `lettucedetect` project. Every command below runs from the repository
root and reads the version from `VERSION`:

```bash
export VERSION=X.Y.Z
```

## 1. Release PR

1. Set the new version in both places:
   - `version` in `pyproject.toml`
   - `__version__` in `lettucedetect/__init__.py`
2. In `CHANGELOG.md`, change the `## [X.Y.Z] - Unreleased` heading to `## [X.Y.Z] - YYYY-MM-DD`
   with the release date.
3. Open a PR named `release: X.Y.Z` and merge it once CI passes.

## 2. Build

Build from a clean checkout of `main` at the merged release commit:

```bash
git checkout main
git pull
git status --short   # must print nothing
rm -rf build dist *.egg-info
python -m pip install --upgrade build twine
python -m build
python -m twine check dist/*
```

## 3. Check the wheel

Every module and prompt file has to be in the wheel. A package directory without an `__init__.py`
is left out without an error, so compare the wheel with the source tree:

```bash
python - <<'EOF'
import pathlib, zipfile

wheel = next(pathlib.Path("dist").glob("lettucedetect-*.whl"))
packaged = set(zipfile.ZipFile(wheel).namelist())
expected = {
    p.as_posix()
    for top in ("lettucedetect", "lettucedetect_api")
    for p in pathlib.Path(top).rglob("*.py")
}
expected |= {
    p.as_posix()
    for p in pathlib.Path("lettucedetect/prompts").iterdir()
    if p.suffix in {".txt", ".json"}
}
missing = sorted(expected - packaged)
if missing:
    raise SystemExit(f"missing from {wheel.name}: {missing}")
print(f"{wheel.name}: all {len(expected)} files present")
EOF
```

## 4. Test

Run the unit suite in your development environment (`pip install -e ".[dev]"`):

```bash
python -m pytest
```

Then install the wheel in a new virtual environment and run one detection. The script runs from
outside the repository, so it imports the installed package and not the source tree. It downloads
`KRLabsOrg/tinylettuce-ettin-17m-en` and must print at least one span, on the wrong "69".

```bash
python -m venv /tmp/lettuce-release
/tmp/lettuce-release/bin/pip install "dist/lettucedetect-$VERSION-py3-none-any.whl"
(cd /tmp && /tmp/lettuce-release/bin/python - <<'EOF'
import os

import lettucedetect
from lettucedetect.detectors import Chunk, SourcesInput, load_detector

assert lettucedetect.__version__ == os.environ["VERSION"], lettucedetect.__version__
detector = load_detector("KRLabsOrg/tinylettuce-ettin-17m-en")
detection = detector.detect(
    SourcesInput(
        sources=[Chunk(id="doc-1", text="The capital of France is Paris. The population of France is 67 million.")],
        question="What is the population of France?",
        answer="The capital of France is Paris. The population of France is 69 million.",
    )
)
assert detection.spans, "no span detected"
for span in detection.spans:
    print(span.start, span.end, repr(span.text), round(span.score, 2))
EOF
)
rm -rf /tmp/lettuce-release
```

## 5. Publish

Upload with your PyPI token (`TWINE_USERNAME=__token__` and `TWINE_PASSWORD=<token>`, or
`~/.pypirc`), then tag the release commit and publish the GitHub release with the version's
changelog section as its notes:

```bash
python -m twine upload dist/*
git tag "v$VERSION"
git push origin "v$VERSION"
awk -v v="$VERSION" 'index($0, "## [" v "]") == 1 {found = 1; print; next}
    found && /^## \[/ {exit} found' CHANGELOG.md > /tmp/release-notes.md
gh release create "v$VERSION" --title "v$VERSION" --notes-file /tmp/release-notes.md
```

Check that https://pypi.org/project/lettucedetect/ shows the new version and that
`pip install lettucedetect==$VERSION` works.
