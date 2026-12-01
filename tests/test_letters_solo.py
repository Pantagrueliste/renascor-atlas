"""Letters with only their place of writing (ratlas.letters_solo): which letters become a point, and on which row."""
import pandas as pd

from ratlas import letters_solo as LS
from ratlas.docs_table import doc_key


def _ends(rows):
    return pd.DataFrame(rows, columns=['coll_slug', 'source_path', 'doc_id', 'role', 'entity_key', 'surface', 'doc_year'])


ENDS = _ends([
    ('ed', 'p/a.xml', 'a', 'sent_from', 'ed:paris', 'Paris', 1600),            # writing only, on the globe      -> point
    ('ed', 'p/b.xml', 'b', 'sent_from', 'ed:paris', 'Paris', 1610),            # both places                     -> arc
    ('ed', 'p/b.xml', 'b', 'sent_to', 'ed:rome', 'Rome', 1610),
    ('ed', 'p/c.xml', 'c', 'sent_from', 'ed:nowhere', 'Nowhere', 1620),        # writing only, no point          -> writing_no_point
    ('ed', 'p/d.xml', 'd', 'sent_from', 'ed:paris', 'Paris', 1630),            # dated in two places             -> writing_two_points
    ('ed', 'p/d.xml', 'd', 'sent_from', 'ed:rome', 'Rome', 1630),
    ('ed', 'p/e.xml', 'e', 'sent_to', 'ed:rome', 'Rome', 1640),                # receipt only                    -> receipt_only
    ('ed', 'p/f.xml', 'f', 'sent_from', 'ed:lutetia', 'Lutetia', 1650),        # a row merged into Paris         -> point on Paris
    ('ed', 'p/g.xml', 'g', 'sent_from', 'ed:troy', 'Troja', 1660),             # taken off the globe by the audit -> writing_no_point
    ('ed', 'p/h.xml', 'h', 'sent_from', 'ed:rome', 'Rome', 1670),              # both, receipt without point     -> both_no_point (not a point)
    ('ed', 'p/h.xml', 'h', 'sent_to', 'ed:nowhere', 'Nowhere', 1670),
])
ROW_ENT = {('ed', 'ed:paris'): 0, ('ed', 'ed:rome'): 1, ('ed', 'ed:lutetia'): 2, ('ed', 'ed:troy'): 3}


def _row(name, members=None, gone=0):
    return [name, 0.0, 0.0, [0] * 10, 0, [], None, 'w', 0, 0, '', 'c', [], 0, members or [], gone]


ROWS = [_row('Paris', members=[[2, 1]]), _row('Rome'), _row('Lutetia', gone=1), _row('Troy')]
CURATION = {'plan': [{'coll_slug': 'ed', 'entity_key': 'ed:troy', 'action': 'unplace'}], 'new_rows': []}


def _recs():
    k = doc_key('ed', 'p/z.xml', 'z')
    letters = pd.DataFrame({'doc_key': [k], 'coll_slug': ['ed'], 'year_from': [1680]})       # a letter with no place at all
    return {r['doc_key']: r for r in LS.classify(ENDS, LS.page_rows(ROW_ENT, ROWS, CURATION), letters)}, k


def test_page_rows_follow_merges_and_audit():
    ro = LS.page_rows(ROW_ENT, ROWS, CURATION)
    assert ro[('ed', 'ed:lutetia')] == 0 and ('ed', 'ed:troy') not in ro and ro[('ed', 'ed:rome')] == 1


def test_classify():
    recs, z = _recs()
    st = {d: recs[doc_key('ed', f'p/{d}.xml', d)]['status'] for d in 'abcdefgh'}
    assert st == {'a': 'point', 'b': 'arc', 'c': 'writing_no_point', 'd': 'writing_two_points', 'e': 'receipt_only', 'f': 'point', 'g': 'writing_no_point',
                  'h': 'both_no_point'}
    assert recs[z]['status'] == 'no_place'
    assert recs[doc_key('ed', 'p/f.xml', 'f')]['from_row'] == 0


def test_apply_adds_points_only():
    recs, _ = _recs()
    D = {'slugs': ['ed'], 'letters': [[0, 1, [[0, [0] * 6 + [1, 0, 0, 0], 1]], ['0']]], 'lstats': {'letters': 9, 'in_edges': 1}}
    assert LS.check_edges(list(recs.values()), D)['pairs_differing'] == 0
    lists, rep = LS.apply(D, list(recs.values()))
    solo = [e for e in D['letters'] if e[1] == LS.NO_PLACE]
    assert len(solo) == 1 and solo[0][0] == 0 and solo[0][2] == [[0, [0, 0, 0, 0, 0, 0, 1, 0, 1, 0], 2]]
    assert D['lstats']['writing_only'] == 2 and D['lstats']['in_edges'] == 1 and rep['letters'] == 2
    assert sorted(len(v) for v in lists.values()) == [2] and len(D['letters']) == 2
