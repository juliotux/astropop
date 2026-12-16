---
name: astropop-catalogs
description: Maintain Astropop SIMBAD, VizieR, and Gaia queries and their mocked functionality and bounded live conformance tests, including schema changes, timeouts, and complete query results.
---

# Astropop catalogs

Read the affected implementation in `astropop/catalogs/`, the corresponding tests in `tests/test_catalogs_online.py`, and the applicable VizieR YAML. Verify the installed Astroquery API and actual response shape before changing an endpoint or column name.

## Compatibility invariants

- SIMBAD can return degree-valued lowercase coordinates or legacy sexagesimal uppercase coordinates. Never infer hour-angle units from the semantic name RA alone. Handle both `None` and empty tables before indexing.
- TAP photometry may have multiple rows per source/filter. Preserve source identity, band case, masks, proper motions, and bibliographic information when normalizing it.
- Choose cone-search matches by separation rather than trusting response order. Identifier priority and prefix boundaries matter; substring matching can select a different catalog designation.
- VizieR column aliases must work in outgoing column selection and incoming response normalization without renaming an already normalized column twice. Check sort-column names and epoch values against the configured time format.
- Gaia asynchronous queue delays do not establish that a URL changed. Preserve the requested query mode and document timeout limitations honestly.
- Where synchronous Gaia pagination is implemented, preserve integer source IDs, magnitude/cone filters on every page, exact column matching, final angular-distance ordering, and failure rather than partial results. Include page boundaries and IDs above `2**53` in deterministic coverage.
- Keep timeout changes scoped to the client's connections, restore patched methods, close connections, and share a deadline across retries/pages. A socket timeout is not a hard deadline covering every DNS, streaming, or parsing step.

## Mocked behavior and live conformance

Read `tests/data/catalog_responses/README.md` before changing playback or recording.
The suites have different purposes:

```sh
python -m pytest tests/test_catalogs_online.py --remote-data=none
python -m pytest tests/test_catalogs_online_conformance.py --remote-data=any
```

Keep catalog functionality and edge cases in `test_catalogs_online.py`, using
HTTP recordings or mocked tables. That suite must remain mocked even when
`--remote-data=any` is supplied. Unknown requests fail instead of falling back
to the network. Keep compact fixtures per catalog and strict matching of query
criteria; normalize ordering only where harmless (such as simple SELECT lists).

Only `test_catalogs_online_conformance.py` makes routine live queries. Check raw
server columns, units and value types before adapter normalization; do not repeat
functional cases or assert fixed source counts/magnitudes. Use numeric centers,
small cones and bounded row limits. Avoid automatic reruns, dense-field searches,
name-resolution requests and repeated mirror probes that multiply traffic.
Use the existing `find_mirror` feature once per service and reuse the selected
server across conformance clients (including Gaia sharing VizieR). Account for
Astroquery metadata requests during setup. Disable result caches in both suites.
Keep exactly one live CI environment, including Gaia; ordinary jobs remain offline.

Refresh recordings only through explicit `--record-catalogs --remote-data=any`,
selecting affected cases where practical and using one writer process. This is
maintenance, not a second live functional CI mode. Review cookies/credentials and
unrelated changes, then rerun playback. A Gaia opt-out must never skip mocked
Gaia cases. Report a failed live request separately from deterministic validation;
recorded responses do not prove current service availability.

Keep helpers inside their owning test classes where practical. Expect deliberate
no-result/proper-motion warnings around the precise call, not through global
suppression. Preserve deterministic tests for query construction, masks, source
identity, complete results and supported Astroquery versions when changing APIs.
