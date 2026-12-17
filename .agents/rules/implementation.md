# Implementation Rules

- Follow [python-codestyle.md](python-codestyle.md), neighboring Python conventions, and NumPy-style docstrings. Prefer the smallest change that fixes the cause while preserving public behavior.
- For API changes across supported dependency versions (especially `astropy`, `photutils`, and `astroquery`), follow [the dependencies skill](../skills/astropop-dependencies/SKILL.md): split with parsed version/capability checks, test both paths, keep the latest path as the primary covered branch, and mark only legacy fallback branches `# pragma: no cover`.
- Preserve physical units, coordinate frames/epochs, masks, uncertainties, shapes, and in-place semantics unless the task explicitly changes them.
- Add regression coverage for behavioral fixes. Do not delete operations from exception or nonmutation tests just because their return values are unused.
- Use `tmp_path` for disposable files/directories. Never hand a shared directory such as the system temporary root to an object that deletes its cache directory.
- Test interpreter shutdown in a child process. Never call `atexit._run_exitfuncs()` inside pytest: it can stop coverage measurement and execute unrelated handlers.
- Keep helpers inside their owning test classes where practical. Put genuinely shared fixtures in `conftest.py`; avoid one-off test files when an existing module fits.
