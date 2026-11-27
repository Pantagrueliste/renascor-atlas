"""Rapport section 2, point 13: ONE authority table for licences (data/licences.tsv), read again before the release.

The modules keep their LICENCE / TIER constants (the writer stamps every row with them); this test fails when a module and the table
disagree, so a licence is changed in one reviewed place and the other follows."""
from pathlib import Path

import pandas as pd

from ratlas.collections import discover

TABLE = Path(__file__).resolve().parents[1] / 'data' / 'licences.tsv'


def test_table_covers_every_collection_and_agrees_with_the_modules():
    t = pd.read_csv(TABLE, sep='\t', dtype=str, keep_default_na=False).set_index('slug')
    mods = discover()
    assert set(t.index) == set(mods), set(t.index) ^ set(mods)
    for slug, col in mods.items():
        m = col.module
        assert t.loc[slug, 'licence'] == m.LICENCE, slug
        assert t.loc[slug, 'tier'] == m.TIER, slug
        assert t.loc[slug, 'renascor_ids'] == ';'.join(m.RENASCOR_IDS), slug


def test_context_policy_follows_the_tier():
    t = pd.read_csv(TABLE, sep='\t', dtype=str, keep_default_na=False)
    assert set(t['tier']) <= {'T1', 'T2', 'T3'}
    assert (t[t['tier'] == 'T3']['context_stored'] == 'no').all()
    assert (t[t['tier'] != 'T3']['context_stored'] == 'yes').all()
    # an ND licence or an open audit point is flagged for the owner's decision before the release
    nd = t[t['no_derivatives'] == 'yes']
    assert len(nd) >= 3 and (nd['open_point'] == 'yes').all()
    assert (t[t['slug'] == 'abacus']['tier'] == 'T3').all()
