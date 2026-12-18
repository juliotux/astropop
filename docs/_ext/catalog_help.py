"""Render catalog help from built-in catalog classes without querying services."""

from __future__ import annotations

from typing import TYPE_CHECKING

from docutils import nodes
from sphinx.util.docutils import SphinxDirective

if TYPE_CHECKING:
    from sphinx.application import Sphinx


class CatalogHelp(SphinxDirective):
    """Insert the same local help text returned by a built-in catalog class."""

    required_arguments = 1
    has_content = False

    def run(self) -> list[nodes.Node]:
        """Track catalog module dependencies and display local help text."""
        from astropop.catalogs import gaia, get_catalog, simbad, surveys

        name = self.arguments[0]
        try:
            cat_cls = get_catalog(name)
        except KeyError as exc:
            raise self.error(f'Unknown built-in catalog: {name}') from exc
        for mod in (surveys, gaia, simbad):
            if mod.__file__:
                self.env.note_dependency(mod.__file__)
        text = cat_cls.help()
        return [nodes.literal_block(text, text, language='text')]


def setup(app: Sphinx) -> dict[str, bool]:
    """Register the local catalog-help directive for Sphinx builds."""
    app.add_directive('catalog-help', CatalogHelp)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
