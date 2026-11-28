"""Alice Thornton's Books: Remembrances of a Woman's Life in the Seventeenth Century (King's Digital Lab, 2021-25).

Digital edition by Cordelia Beattie, Suzanne Trill, Joanne Edge, Sharon Howard. Raw data: the 'edition' branch of
github.com/kingsdigitallab/alice-thornton, harvested 2026-11-28 into ``renascor_2026-11b/alice-thornton-books``
(two tarballs: the full repo 'main' and the 'edition' branch).

What is special here
  * only the four TEI texts are read (``texts/*/*.xml``: Book of Remembrances, Books One to Three); the zoomify
    ``ImageProperties.xml`` of the facsimile viewer in the 'main' tarball are not documents;
  * the edition ships its own authority files ``entities/people.xml`` and ``entities/places.xml``: the generic
    register detection loads them once in ``prepare()``;
  * the books are autobiographical narrative with embedded letters: ``persName`` / ``placeName`` in the running
    text carry ``ref`` to the authority files; dating from the TEI header.

Licence: CC BY-NC-ND 4.0 (project site footer, thornton.kdl.kcl.ac.uk); tier T2, no derivatives (see licences.tsv).
"""
from __future__ import annotations

from .generic_tei import GenericTEI

SLUG = 'alice_thornton_books'
COLLS = ['renascor_2026-11b/alice-thornton-books']
RENASCOR_IDS = ['alice-thornton-books']
LICENCE = 'CC-BY-NC-ND-4.0'       # site footer: CC BY-NC-ND (version taken as 4.0)
TIER = 'T2'
DESCRIPTION = "Alice Thornton's four autobiographical Books (TEI) with the edition's people/places authority files"
OPTIONS = {'default_years': (1640, 1668)}   # the Books narrate c. 1640-1668; the header only carries the 2025 edition date


_REGISTERS = ('entities/people.xml', 'entities/places.xml')


class Extractor(GenericTEI):
    def iter_files(self, ctx, include_dups=False):
        # the four books under texts/ plus the authority files (extracted as no-ops, loaded once by prepare())
        return [r for r in super().iter_files(ctx, include_dups)
                if '/texts/' in r.path or any(r.path.endswith('/' + f) for f in _REGISTERS)]


EXTRACTOR = Extractor()
