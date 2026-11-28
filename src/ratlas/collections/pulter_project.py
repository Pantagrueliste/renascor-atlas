"""The Pulter Project: Poet in the Making (Northwestern University / Brock University).

Digital edition of the poems (and verse letters) of Hester Pulter (1605-1678), ed. Wendy Wall, Leah Knight et al.
Raw data: github.com/MADStudioNU/the-pulter-project, harvested 2026-11-28 into
``renascor_2026-11b/pulter-project`` (master tarball).

What is special here
  * only the 121 poem files are read (``pulter-poems/pulter_NNN.xml``); ``_pulter_000.xml`` is an encoding
    template and the ``.run/*.xml`` files are oXygen project descriptors, not documents;
  * ``persName`` / ``placeName`` in the poems; several poems are verse letters with an addressee in the header;
  * dating: many headers carry no date; the documented project scope is c. 1620s-1650s, so the collection
    default is used (``default_years``).

Licence: CC BY-NC-SA 4.0 (project site footer, pulterproject.northwestern.edu); tier T2 (see licences.tsv).
"""
from __future__ import annotations

import re

from .generic_tei import GenericTEI

SLUG = 'pulter_project'
COLLS = ['renascor_2026-11b/pulter-project']
RENASCOR_IDS = ['pulter-project']
LICENCE = 'CC-BY-NC-SA-4.0'       # site footer
TIER = 'T2'
DESCRIPTION = "Hester Pulter's 121 TEI poems (incl. verse letters), c. 1620s-1650s"
OPTIONS = {'default_years': (1620, 1660)}

_POEM = re.compile(r'/pulter-poems/pulter_\d+\.xml$')


class Extractor(GenericTEI):
    def iter_files(self, ctx, include_dups=False):
        return [r for r in super().iter_files(ctx, include_dups) if _POEM.search(r.path)]


EXTRACTOR = Extractor()
