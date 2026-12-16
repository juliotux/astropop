---
name: astropop-bugs
description: Track open Astropop bugs as concise one-file-per-bug reports under .agents/bugs/, and delete each report when the bug is fixed.
---

# Astropop bug tracking

Keep open bug reports under `.agents/bugs/` as small, concise Markdown files—**one file per bug**. Do not accumulate resolved reports or large monolithic audit files.

## Naming and location

- Directory: `.agents/bugs/`
- Filename: `<area>-<short-kebab-slug>.md` (lowercase ASCII, e.g. `polarimetry-theor-sigma-quarterwave.md`, `framedata-setup-filename-pathlike.md`).
- Area matches the repository commit prefix (`astrometry`, `catalogs`, `ci`, `docs`, `file_collection`, `fits_utils`, `flags`, `framedata`, `image`, `logger`, `math`, `photometry`, `polarimetry`, `py_utils`, `testing`).

## Report format

Keep every report short and actionable—only what is needed to reproduce, fix, and verify the bug:

```markdown
# [High|Medium|Low] <area>: <short summary>

- **Location:** `<path>` (`<symbol or lines>`)
- **Severity:** High | Medium | Low

## Problem

One short paragraph or bullet list describing the defect and why it happens.

## Fix / Acceptance criteria

- Concrete behavioral fix and edge cases to cover.
- Regression test(s) that verify the fix.
```

## Lifecycle rules

1. **Before filing a new bug**, check `.agents/bugs/` to avoid duplicates.
2. **When fixing a bug:**
   - Implement the fix and regression tests following the relevant module skill (`astropop-scientific-code`, `astropop-catalogs`, `astropop-ci`, etc.).
   - **Delete the corresponding file from `.agents/bugs/` once the bug is fixed and verified.** Never leave resolved bug reports in `.agents/bugs/` or mark them `FIXED` in place.
3. **Partial fixes:** If a report tracks several tightly coupled defects in one area and only some are resolved, edit the report to remove the fixed items so only open work remains; delete the file once nothing open remains.
4. Keep `.agents/bugs/` free of generated outputs or large raw logs; link or summarize reproducers instead.
