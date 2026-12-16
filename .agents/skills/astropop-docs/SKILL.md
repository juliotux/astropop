---
name: astropop-docs
description: Write or repair Astropop reStructuredText guides, NumPy-style API docstrings, and Sphinx examples using the behavior implemented on the current branch.
---

# Astropop documentation

Read the implementation, nearby tests, and the relevant guide under `docs/`. Keep constructor APIs distinct from conversion helpers and describe actual defaults, mutation behavior, units, masks, and uncertainty semantics.

## Module guides and tutorials

Use `docs/modules/polarimetry/index.rst` as the editorial model: explain the module's scientific model, then its classes and functions, their options, results, equations, figures, references, and focused examples.

- **Document every public function and class in prose.** Explain what each does, when to use it, how to call it, and how to interpret the result (inputs, units, defaults, choices, outputs, limitations). API lists or generated signatures do not replace prose.
- **Keep simple examples in every module guide.** Explain the example before the code and show useful outputs afterward. Retain distinct input forms when they teach different behavior (for `SourcesCatalog`: astrometry-only, plain multi-band magnitudes, and multi-band `QFloat` magnitudes with errors).
- **Preserve teaching coverage when editing.** Move general workflows or cross-module pipelines to `docs/tutorials/`, leaving a basic example and a link in the module guide. Update incoming links and remove superseded pages (no orphan pages or compatibility stubs).
- **Add technical detail and citations where relevant.** Prefer original articles and widely used software docs; verify each claim against Astropop's actual implementation. Every `.. [n]` entry in `References` (both `.rst` guides and Python docstrings) **must** be cited inline as `[n]_`, using `:doi:` and `:bibcode:` roles from `docs/conf.py`.

## Structure, docstrings, and Sphinx contracts

- **Avoid duplicating types.** Annotations are the source of parameter/return types (`sphinx_autodoc_typehints` renders them into NumPyDoc fields; verify with `check_docs.py --html`). Omit duplicate types in NumPy-style docstrings, but retain parameter/return names, units, shapes, defaults, and errors. See `astropop-typing` for alias rules (`ImageLike`, `ImageInput`, etc.).
- **Explain named strategies explicitly.** Document every literal string choice (e.g., `'or'` combines bits by OR, `'and'` keeps common bits, `'no_merge'` produces zero flags).
- **Sphinx nitpicky & docutils hygiene (`nitpicky = True`, `-W`):**
  - Single backticks (`` `name` ``) in docstrings resolve as `:py:obj:` targets. Use double backticks (```` ``...`` ````) for non-API signatures (e.g., `` ``_compute_transform(...)`` ``) and external packages absent from `intersphinx_mapping` (e.g., `` ``astroscrappy`` ``).
  - Always leave a blank line before nested bullet lists inside `Parameters`/`Returns` descriptions to avoid docutils `Block quote ends without a blank line` warnings.
  - Do not add self-referential `:doc:` links inside a page's own diagnostic table.
  - Preserve existing CRLF line endings in source files that use them (e.g., `astropop/image/register.py`, `astropop/polarimetry/__init__.py`).
- **Canonical layout:** Use `docs/getting_started/`, `docs/tutorials/` (grouped under real subsection landing pages listing prerequisites, inputs, outputs, and external/network requirements), `docs/modules/` (explanatory guide + integrated `Reference/API`), `docs/development/`, and `docs/project/`. Keep one indexed declaration per symbol; never edit or commit generated `docs/api/` files. Consult [documentation maintenance](../../../docs/development/documentation.rst).

## Examples and scientific behavior

Use standard `code-block:: python` directives for recipes and `code-block:: text` for stored console transcripts. Do not add IPython directives or execution-only options. Keep deterministic prompted examples and plot directives where execution is useful; static code blocks are not executed. Render VizieR help with `catalog-help`, using packaged configuration without constructing a catalog or querying services.

Separate logical steps in examples with blank lines, including the bodies of
long loops. Add comments immediately beside small steps whose purpose, units,
coordinate direction, selection rule or scientific assumption needs explanation.
Explain why that operation is needed; do not merely restate the next line or
add a title comment at the start of each block. Simple self-explanatory snippets
need no forced commentary. Preserve existing outputs and keep these comments
and blank lines in generated notebook companions too.

Seed random generators in executable examples and plots. Distinguish pytest
examples, Sphinx plot execution, stored transcripts, static recipes and
stored notebooks. Rendering or syntax-checking a notebook does not execute its
workflow; do not report it as executed.

For FrameData guides, check shape/dtype constraints, copying and array sharing, metadata/WCS, FITS extension selection, overwrite defaults, and whether interchange preserves Boolean masks or full flag bits. Document only storage/configuration features available on this branch.

## Direct Jupyter notebooks (``.ipynb``)

Real-data end-to-end tutorials under `docs/tutorials/real_data/` are pre-executed `.ipynb` notebooks rendered directly by Sphinx via `myst-nb` (`nb_execution_mode = 'off'`), keeping CI/Read the Docs builds offline and free of `pandoc`:

- **Use standard Markdown in notebook cells.** Write notebook prose in standard CommonMark / GitHub-Flavored Markdown so downloaded `.ipynb` files render cleanly in JupyterLab, VS Code, and GitHub as well as in Sphinx. Do **not** use MyST-only roles or colon fences (`{doi}`, `{bibcode}`, `{doc}`, `{ref}`, `{class}`, `{func}`, `:::{note}`, `:::{tip}`) inside `.ipynb` files:
  - Write citations as standard links (`[doi: ...](https://dx.doi.org/...)`, `[2023A&A...674A..33G](https://ui.adsabs.harvard.edu/abs/2023A%26A...674A..33G)`). Keep `:doi:` and `:bibcode:` roles for `.rst` guides and Python docstrings.
  - Link internal pages with relative Markdown links (`[guide](../photometry/photometric_calibration.rst)`, `[memory guide](../../modules/image/imcombine.rst#imcombine-memory-planning)`), symbols in backticks (`` `AstrometrySolver` ``), and callouts as standard Markdown blockquotes (`> **Note — ...:** ...`).
- **Ship real pre-executed outputs, not snapshot fallbacks.** Execute `.ipynb` tutorials locally in place (for example via `nbclient`) against real Astrometry.net/catalog workflows so all tables and PNG figures live inside the notebook outputs. Do not store static catalog snapshots or duplicated figure PNGs under `docs/_static/`.
- **Include full reduction diagnostics.** Show master bias/flat images, source flux and individual local-sky histograms, PSF/alignment diagnostics, and final scientific plots.

## Scientific plots and diagrams

- Use inline `.. mermaid::` diagrams for workflows, dependencies, architecture
  and storage ownership. Let the diagram engine lay out nodes and arrows;
  do not draw these schemes with Matplotlib. Use captions and alternative text, and split large diagrams into readable
  stages. Review browser rendering, light/dark themes and fullscreen viewing;
  a Sphinx build alone does not validate Mermaid syntax.
- Use Matplotlib for scientific plots, image displays and spatial/data
  annotations. Code these with the Sphinx `.. plot::` directive
  and set `:include-source: false` explicitly.
- Keep the plotting code inside the `.rst` page whenever possible. A simple,
  self-contained figure must not be moved into a separate Python script merely
  to shorten the RST. Ordinary imports of NumPy, Matplotlib or the public API do
  not by themselves require an external plotting script.
- Use an external Python script only when the plot needs to call functions
  defined in another file, such as a shared workflow or reusable figure helper.
  Explain the shared dependency and keep the source tracked for rebuilds.
- Keep labels, units, alternative text and an explanatory caption. Seed random
  inputs and validate the rendered figure in the Sphinx build.

For a self-contained figure, use this form:

```rst
.. plot::
    :include-source: false
    :alt: Signal measured in three successive exposures.
    :caption: A small illustrative sequence, plotted directly from the RST.

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [10, 12, 11], marker='o')
    ax.set(xlabel='Exposure number', ylabel='Signal (ADU)')
```

## Build and validation

For build failures:

- Check reStructuredText section hierarchy, blank lines before lists, indentation, and balanced inline markup.
- Keep the local checkout first on the documentation import path so autodoc describes the changed source.
- Inspect `docs/conf.py` and docs extras rather than installing arbitrary extensions. `myst-nb` renders `.ipynb` pages natively in Sphinx without requiring `pandoc`.
- Distinguish rendering/autodoc errors, external inventory/network failures, and existing warnings. Do not suppress warnings globally to produce a green build.

For a focused edit, run pytest on the actual changed guide with
`--remote-data=none`. For documentation CI, use `tox -e build_docs`; inspect
`tox.ini` for its current interpreter, extras and command sequence. To run the
underlying checks directly from the repository root:

```sh
python -m pytest docs --remote-data=none
python docs/development/check_docs.py --notebooks
python -m sphinx -b html -E -a -n -W --keep-going docs /tmp/astropop-docs-build
python docs/development/check_docs.py --html /tmp/astropop-docs-build
```

When moving tutorial sources, update `SOURCE_PAGES` in
`docs/_ext/tutorial_notebooks.py`, the bundle source copying, figure replay,
pytest fixtures, and notebook links together. Execute both sequential and
independent notebook modes.

The notebook check validates schema, code syntax and stored errors without
execution. `--inventory` lists authored-example validation modes. Use a fresh
Sphinx environment (`-E`) after moving pages or API declarations to avoid stale indexed
objects; `-a -n -W` rewrites all pages and treats missing references/warnings as
failures. Inspect relevant rendered pages when navigation or layout changes.
Read the Docs PR-preview enablement is a project setting, not proof supplied by
`.readthedocs.yml`; distinguish configured build checks from verified hosted
publication.

Keep generated HTML, temporary images, and build caches out of commits. Use `docs:` for documentation commits and name the affected module when docstring updates are part of its implementation fix.
