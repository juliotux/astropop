---
name: astropop-dependencies
description: Handle deprecated and evolving dependency APIs (especially astropy, photutils, and astroquery) using clean version-split paths that test both branches while excluding only legacy paths from coverage.
---

# Astropop dependency compatibility

Handle API deprecations, signature changes, and removals across supported versions of upstream dependencies—especially `astropy`, `photutils`, and `astroquery`, whose APIs evolve faster than `numpy`/`scipy`.

Inspect `pyproject.toml` (minimum supported versions), `tox.ini` (`olddeps` and `devdeps`), and `.github/workflows/` before introducing a compatibility branch or updating a dependency floor.

## Choosing between a version split and a floor bump

- Maintain compatibility from the `pyproject.toml` / `olddeps` minimum through current releases and `devdeps` unless supporting the old version requires disproportionate complexity or a missing scientific bugfix.
- Do not silence deprecation warnings globally via `pytest` `filterwarnings`; replace or branch away from the deprecated API at the call site so current and `devdeps` runs stay warning-free.
- Do not mix compatibility shims into unrelated fixes. Isolate each API adaptation cleanly with its own regression tests.

## Writing clean version-split paths

Use `packaging.version.Version` rather than lexicographic string comparison on `__version__` (`'0.20' < '0.9'` in ASCII, and string comparisons mishandle `.dev`, `rc`, and multi-digit minor versions like `2.10`). Where useful, combine or replace version checks with explicit capability inspection (such as `hasattr` or `inspect.signature`).

When an `if` / `else` version split is needed:

1. **Keep the latest API path as the primary, covered path.** Write the branch for the newest/current dependency release cleanly with **no** `# pragma: no cover`.
2. **Isolate the legacy/deprecated path and exclude it from coverage.** Place `# pragma: no cover` (`pyproject.toml` `[tool.coverage.report]`) on the `if` or `else` header of the deprecated-version branch so coverage measures only the latest path.
3. **Avoid duplicating scientific logic.** Extract a small compatibility helper or normalize arguments/outputs at the boundary instead of duplicating large calculation blocks across both branches.
4. **Document the upstream change and retirement condition.** Add a concise comment naming the deprecated API and the dependency version after which the legacy branch can be deleted when `pyproject.toml` / `olddeps` moves forward.

Example structure (latest path covered, legacy path excluded from coverage):

```python
from packaging.version import Version
import photutils

# photutils >= X.Y replaced `old_arg` with `new_arg`; drop `else` when floor >= X.Y.
if Version(photutils.__version__) >= Version('X.Y'):
    result = upstream_fn(data, new_arg=value)
else:  # pragma: no cover
    result = upstream_fn(data, old_arg=value)
```

For pre-release compatibility (`devdeps`), check `Version(pkg.__version__).release >= (X, Y)` or `Version(pkg.__version__) >= Version('X.Y.dev0')` when `X.Y.0.devN` precedes `Version('X.Y')` in PEP 440 ordering.

## Testing requirements

Both branches of every version split **must** have automated test coverage:

- **Latest path:** Exercises directly against the installed dependency in ordinary CI and under `devdeps` (`.github/workflows/ci_devdeps.yml`).
- **Deprecated/legacy path:** Add deterministic unit tests in the owning module's test file (using `monkeypatch` on `<pkg>.__version__` and small mock/stub callables or signatures when the current environment does not ship the old API) so the legacy branch cannot silently break even though it carries `# pragma: no cover`.
- Verify any behavior tested under `olddeps` matches `tox.ini` (`py311-test-olddeps`).

## Coverage hygiene

- Never put `# pragma: no cover` on the latest/active code path, and never use it to hide untested logic on current dependencies.
- When `pyproject.toml` and `tox.ini` raise the minimum dependency past a compatibility threshold, remove the obsolete legacy branch, its `# pragma: no cover`, and its version-mocked legacy test together.
