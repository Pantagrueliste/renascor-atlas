"""Natural features on the page (ratlas.page_nature): model rivers drawn as lines, the mountain icon, a river's point on its line."""
import pytest

from ratlas import page_nature as PN


def _m(i, name, lat, lon, kind='n', linked=-1):
    return [i, name, lat, lon, kind, 20, 11, [0] * 10, [], [], linked]


GEOM = {'Q1': {'lines': [[[-3.9, 40.7], [-3.7, 40.4], [-3.5, 40.3]]]}}


def test_model_river_gets_its_line_only_when_it_stands_alone():
    cur = [{'name': 'Manzanares', 'lat': 40.42, 'lon': -3.72, 'qid': 'Q1'}, {'name': 'Tagus', 'lat': 39.5, 'lon': -7.0, 'qid': 'Q2'},
           {'name': 'Volga', 'lat': 49.6, 'lon': 44.1, 'qid': 'Q3'}]
    rows = [_m('ml2:1', 'Manzanares', 40.42, -3.72), _m('ml2:2', 'Manzanares', -30.0, -70.0),      # a namesake far away is not the river
            _m('ml2:3', 'Tagus', 39.5, -7.0, linked=5),                                           # merged into an editor row: drawn by that row
            _m('ml2:4', 'Volga', 49.6, 44.1)]                                                     # no geometry
    out, rep = PN.model_river_lines(rows, GEOM, cur)
    assert out == {'ml2:1': GEOM['Q1']['lines']}
    assert rep['no_point'] == ['Tagus'] and rep['no_line'] == ['Volga'] and rep['drawn'][0][:3] == ['Manzanares', 'ml2:1', 'Q1']


def test_curated_model_rivers_are_well_formed():
    cur = PN.load_model_rivers()
    assert cur and all(c['qid'].startswith('Q') and -90 <= c['lat'] <= 90 and -180 <= c['lon'] <= 180 for c in cur)
    assert len({c['name'] for c in cur}) == len(cur)


def test_a_river_point_far_from_its_line_moves_onto_it():
    rows = [['Ganges', 23.366, 90.533], ['Rhine', 50.0, 7.6]]
    lines = {'0': [[[78.6, 30.1], [83.0, 25.3], [88.2, 24.4]]], '1': [[[7.6, 50.0], [7.7, 50.3]]], 'ml2:9': [[[0, 0], [1, 1]]]}
    moved = PN.anchor_on_line(rows, lines)
    assert [m[0] for m in moved] == ['Ganges'] and rows[0][1:3] == [25.3, 83.0] and rows[1][1:3] == [50.0, 7.6]


def test_patches_apply_once_and_fail_loudly():
    page = '\n'.join(a for a, _ in PN.RIVER_PATCHES + PN.PEAK_PATCHES)
    out = PN.apply_patches(page, PN.RIVER_PATCHES + PN.PEAK_PATCHES)
    assert 'addPeak();' in out and '"peaks"' in out and 'mt:PEAK.has(p.ft)' in out and 'GEO[m.id]' in out
    with pytest.raises(ValueError):
        PN.apply_patches('nothing here', PN.PEAK_PATCHES)


def test_a_river_line_is_cut_where_it_runs_out_to_sea(tmp_path):
    f = tmp_path / 'trims.tsv'
    f.write_text('qid\tname\tside\tlimit\tnote\nQ1644\tElbe\twest\t8.70\t\n', encoding='utf-8')
    rows = [['Elbe', 53.5, 10.0, 0, 0, 0, 'Q1644'], ['Weser', 53.0, 8.8, 0, 0, 0, 'Q1650']]
    lines = {'0': [[[10.0, 53.5], [9.0, 53.8], [8.71, 53.87], [8.5, 53.95], [8.25, 54.0]]], '1': [[[8.8, 53.0], [8.5, 53.5], [8.2, 53.9]]]}
    assert PN.trim_rivers(rows, lines, f) == [['Elbe', 0, 2]]
    assert lines['0'][0][-1] == [8.71, 53.87] and len(lines['1'][0]) == 3
    assert PN.trim_rivers(rows, {'0': [[[10.0, 53.5], [9.0, 53.8]]]})[0][0] == 'Elbe'          # the curated file is read
