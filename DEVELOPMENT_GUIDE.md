# emulynx Development Guide

This document provides a guide for contributing to the development of this project, and can include information such as design principles, core abstractions, API conventions, development workflow, and best-practices.

## Design Goals and North Stars
**CRITICAL: Always keep these design principles in mind when making changes to the project.**

**Correctness is the Top Priority.** The code should include thorough tests. Any approximations should be clearly documented and communicated to the user.

**Code should be modular and use a few consistent APIs.**

**Make Easy Things Easy, Hard Things Possible.** Common use cases should require minimal configuration or set up, but users should also be able to perform complex work.

**Code should follow a standard format** with automatic formatting supported by `ruff`.

**Code should be documented.** Docstrings should provide sufficient API information, such as parameter explanations, for users to understand the code.

## Pragmatic Validation

Validate real scientific and API hazards cleanly without building defensive walls against contrived inputs:

- **Guard real hazards at external boundaries:** Check for silent correctness bugs that realistic users or pandas/NumPy/Arrow workflows actually hit at entry boundaries (user parameters, `ObsTable`/`SurveyInfo`, external catalog ingestion) — `bool` passed as an integer or float parameter, `NaN`/`pd.NA`/`±inf` in coordinates, draw keys, or filter thresholds, bare `str` where a sequence of strings is expected, `uint64 >= 2**63` wraparound on external catalog IDs before signed `int64` hashing, and misaligned DataFrame/Series indexes.
- **Trust internal pipeline invariants:** Do not add `int64` overflow guards to internal 0-based sequential counters (`local_object_id`, `scene_id`, `obs_idx`) or re-validate invariants already enforced by `Workspace`/`SceneHistory` (e.g., `detections.mjd == visit.mjd`). Before keeping any defensive check or edge-case test, verify a realistic user or shipped-pipeline trigger exists; if the only trigger is a synthetic test constructing impossible internal state, delete the guard rather than adding a test to cover it.
- **Do not harden against adversarial or exotic subtypes:** Trust Python type annotations, `mypy`, and natural NumPy/pandas exceptions rather than writing custom element-by-element dispatch loops for `collections.deque`, `UserList`, `np.timedelta64`/`datetime64`, `np.complexfloating`, `pd.SparseDtype`, `(str, Enum)` subclasses, `np.ma.MaskedArray`, `10**400` thresholds, or deliberate `setflags(write=True)` bypasses.
- **Keep isolation proportional:** Scientific users are collaborators, not hostile plugins. Prefer standard read-only flags (`arr.flags.writeable = False`) and normal DataFrame copies over recursive `copy.deepcopy` on every cell or copying entire scene tables (`ComponentTable`) on every visit, which hurts readability and runtime performance.
- **Share internal validation helpers:** Do not copy-paste `_INT64_MIN`/`_INT64_MAX`, integer-array coercion, or string-sequence normalizers across modules. Put shared internal validators in one lightweight internal module (e.g., `emulynx._validation`) and reuse them across PRs.
- **Avoid test bloat:** Test real invariants, numerical/statistical oracles, and realistic failure modes rather than enumerating contrived Python/NumPy container permutations.

## Common Commands

```bash
# All tests
python -m pytest

# Parallel tests
python -m pytest -n auto

# Lint and format (let the linter fix style — do not hand-tune)
ruff check src/ tests/
ruff format src/ tests/
# Pre-commit (runs ruff lint/format, workflow/pyproject schema checks, pytest, etc.)
pre-commit run --all-files

# Build docs
sphinx-build -M html ./docs ./_readthedocs
```

## Repository Structure

```
src/emulynx/             Main package
tests/emulynx/           Test suite
docs/                             Sphinx documentation sources
benchmarks/                       ASV performance benchmarks
```


## Testing Conventions

- **File naming:** `tests/emulynx/<SUBDIR>/test_<name>.py`, mirroring the `src/emulynx/` layout.
- **Fixtures:** defined in `tests/conftest.py`. Use existing fixtures, do not duplicate test data.
- Default test run: `python -m pytest`
