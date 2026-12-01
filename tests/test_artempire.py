"""ArtEmpire (a database, not TEI): reading the links of a document, placing its places, adding them to a built page."""
import json

from ratlas import artempire_globe as AG
from ratlas.collections import artempire as AE

OLMEDO = {'id_lugar': 290, 'nombre': 'Olmedo'}
BASIC = [{'id_document': 1772, 'tipo': 'Carta', 'subtipo': 'Cédula', 'titulo': 'Pedro Arias de Avila, donsel', 'fecha_emision': '1453-01-17T00:00:00.000Z',
          'precision_fecha_emision': '=', 'lugar_emision': OLMEDO, 'lugar_recepcion': None}]
PEOPLE = [{'id_persona_historica': 2634, 'nombre': 'Diego Arias Dávila', 'tipo_atr_doc': None},
          {'id_persona_historica': 3295, 'nombre': 'El Rey Juan II', 'tipo_atr_doc': 'Emisor'},
          {'id_persona_historica': 2633, 'nombre': 'Pedrarias  Dávila', 'tipo_atr_doc': 'Destinatario'},
          {'id_persona_historica': 9, 'nombre': 'Desconocido', 'tipo_atr_doc': 'Vendedor'}]
PLACES = [{'id_lugar': 290, 'nombre': 'Olmedo', 'tipo_lugar': 'Ciudad'}, {'id_lugar': 217, 'nombre': 'Panamá ', 'tipo_lugar': 'Ciudad'},
          {'id_lugar': 354, 'nombre': 'Desconocido', 'tipo_lugar': None}]


def test_geometry_point_polygon_and_a_longitude_one_turn_off():
    assert AE.geom_point('{"type":"Point","coordinates":[-4.68669,41.2870983]}') == (41.287098, -4.68669, 'Point')
    lat, lon, shape = AE.geom_point('{"type":"Polygon","coordinates":[[[-440.4,7.9],[-440.2,7.9],[-440.2,8.1],[-440.4,8.1],[-440.4,7.9]]]}')
    assert shape == 'Polygon' and abs(lat - 8.0) < 1e-6 and abs(lon + 80.3) < 1e-6          # -440.3 is -80.3
    assert AE.geom_point('') is None and AE.geom_point(None) is None and AE.geom_point('{"type":"Point","coordinates":[0,200]}') is None


def test_document_facts_roles_and_no_double_count_of_the_place_of_issue():
    d = AE.read_document(1772, basic=BASIC, people=PEOPLE, places=PLACES)
    assert d['year'] == 1453 and d['type'] == 'Carta' and d['subtype'] == 'Cédula'
    assert d['from'] == (290, 'Olmedo') and d['to'] is None
    assert d['places'] == [(217, 'Panamá')]                       # Olmedo is the place of issue, listed again; the placeholder is not a place
    assert [(p[0], p[2]) for p in d['persons']] == [(2634, 'mention'), (3295, 'sender'), (2633, 'addressee')]
    assert d['persons'][2][1] == 'Pedrarias Dávila'


def test_document_date_falls_back_on_the_catalogue_list():
    d = AE.read_document(5, basic=[{'tipo': 'Poder', 'fecha_emision': None}], people=[], places=[], listed={'fecha_inicio': '1540-02-01T00:00:00.000Z', 'css': 'AGI, x'})
    assert d['year'] == 1540 and d['shelfmark'] == 'AGI, x' and d['from'] is None


def test_place_types_from_the_database_and_from_the_name():
    assert AG.place_type('Villa', 'Villa de los Santos')[:2] == ('town', 'c')            # the folded key writes u for v
    assert AG.place_type('Ciudad', 'Hospital de San Sebastían, Panamá')[:2] == ('building', 'b')
    assert AG.place_type('', 'Convento de La Merced')[:2] == ('monastery', 'b')
    assert AG.place_type('Isla', 'Isla de Taboga')[:2] == ('island', 'a')
    assert AG.place_type('Ciudad', 'Ciudad de los Reyes')[:2] == ('city', 'c')
    assert AG.place_type(None, 'Nicaragua') == ('other', 'u', 'none')


def _page():
    rows = [
        ['Madrid', 40.417, -3.704, [0, 0, 5, 0, 0, 0, 0, 0, 0, 0], 1, [0], None, 'r', 1, 5, 'Madrid', 'c', [[0, [0, 0, 5, 0, 0, 0, 0, 0, 0, 0]]], 3],
        ['Cartagena', 37.602, -0.984, [0, 0, 2, 0, 0, 0, 0, 0, 0, 0], 1, [0], 'Q162615', 'w', 1, 2, 'Cartagena', 'c', [[0, [0, 0, 2, 0, 0, 0, 0, 0, 0, 0]]], 4],
        ['Spain', 40.2, -3.5, [0, 0, 7, 0, 0, 0, 0, 0, 0, 0], 1, [0], 'Q29', 'w', 1, 7, 'Hispania', 'a', [[0, [0, 0, 7, 0, 0, 0, 0, 0, 0, 0]]], 5],
        ['Seville city', 37.389, -5.984, [0, 0, 3, 0, 0, 0, 0, 0, 0, 0], 1, [0], 'Q8717', 'n', 1, 3, 'Hispalis', 'c', [[0, [0, 0, 3, 0, 0, 0, 0, 0, 0, 0]]], 6],
        ['Panama', 8.5, -80.0, [0, 0, 1, 0, 0, 0, 0, 0, 0, 0], 1, [0], 'Q804', 'w', 1, 1, 'Panama', 'a', [[0, [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]]], 7],
    ]
    D = {'slugs': ['bullinger'], 'entries': [[['bullinger-digital', 'Bullinger Digital']]], 'quarters': list(range(1450, 1700, 25)), 'rows': rows, 'mentions': 18,
         'wd': {'Q29': ['country', [], '', '', '', {'es': ['España'], 'fr': ['Espagne']}, 0], 'Q8717': ['city', [], '', '', '', {'es': ['Sevilla']}, 0],
                'Q804': ['country', [], '', '', '', {'es': ['Panamá']}, 0]},
         'letters': [[0, 3, [[0, [0, 0, 1, 0, 0, 0, 0, 0, 0, 0], 1]], ['0']]], 'lstats': {'letters': 10, 'in_edges': 1, 'sender_only': 'x'}, 'share': 0.9,
         'types': {}, 'extra': {}}
    STR = {'o': {'3': 0}, 'mx': [], 'ns': 16, 'xs': []}
    ND = [5, 2, 7, [3, 0], 1]
    html = '<script>\nconst D = ' + json.dumps(D, ensure_ascii=False) + ';\nconst STR = ' + json.dumps(STR) + ';\nSTR.mx = new Set(STR.mx);\nconst ND = ' + json.dumps(ND) \
        + ';  // documents, see https://example.org/x\n' + '\n'.join(a for a, _ in AG.PAGE_PATCHES) + '\n</script>'
    return html, D


PLACES_T = [
    {'id': 284, 'name': 'Madrid', 'note_type': 'Ciudad', 'lat': 40.4168, 'lon': -3.7038},
    {'id': 285, 'name': 'Sevilla', 'note_type': 'Ciudad', 'lat': 37.3891, 'lon': -5.9845},
    {'id': 451, 'name': 'España', 'note_type': None, 'lat': 39.33, 'lon': -4.84},
    {'id': 300, 'name': 'Cartagena', 'note_type': 'Ciudad', 'lat': 10.39, 'lon': -75.48},           # Cartagena de Indias: a namesake of the Spanish town
    {'id': 217, 'name': 'Panamá', 'note_type': 'Ciudad', 'lat': 9.0066, 'lon': -79.4855},            # the town is not the country of the same name
    {'id': 218, 'name': 'Nombre de Dios', 'note_type': 'Ciudad', 'lat': 9.58, 'lon': -79.475},
    {'id': 999, 'name': 'Acla', 'note_type': 'Villa', 'lat': None, 'lon': None},
]


def test_decide_attach_namesake_new_and_unplaced():
    _, D = _page()
    dec = {d['id']: d for d in AG.decide(PLACES_T, D)}
    assert (dec[284]['action'], dec[284]['row']) == ('attach', 0)
    assert (dec[285]['action'], dec[285]['row']) == ('attach', 3)          # Sevilla is found through the Spanish Wikidata name of the point
    assert (dec[451]['action'], dec[451]['row'], dec[451]['kind']) == ('attach', 2, 'a')     # untyped: a country within 400 km of the atlas's point
    assert dec[300]['action'] == 'homonym' and dec[300]['row_name'] == 'Cartagena' and dec[300]['km'] > 5000
    assert dec[217]['action'] == 'homonym'                                 # kind c against the country (kind a)
    assert dec[218]['action'] == 'new'
    assert dec[999]['action'] == 'unplaced'


def test_curation_overrides_the_rule():
    _, D = _page()
    cur = {300: {'action': 'drop', 'note': 'test'}, 284: {'action': 'apart'}, 999: {'action': 'coord', 'lat': '8.8', 'lon': '-77.7'},
           218: {'action': 'attach', 'target': 'Madrid'}, 451: {'action': '', 'type': 'kingdom'}}
    dec = {d['id']: d for d in AG.decide(PLACES_T, D, cur)}
    assert dec[300]['action'] == 'drop' and dec[284]['action'] == 'homonym' and dec[999]['action'] == 'new' and dec[999]['lat'] == 8.8
    assert (dec[218]['action'], dec[218]['row']) == ('attach', 0)
    assert dec[451]['type'] == 'kingdom' and dec[451]['action'] == 'attach'


def _doc(i, year, typ='Carta', frm=None, to=None, persons=()):
    return {'id': i, 'type': typ, 'subtype': typ, 'title': f'Doc {i}', 'year': year, 'date': f'{year}-01-01' if year else None, 'from': frm, 'to': to,
            'places': [], 'persons': list(persons)}


def test_letters_counts_and_arcs():
    docs = [_doc(1, 1520, frm=(284, 'Madrid'), to=(217, 'Panamá')), _doc(2, 1521, frm=(284, 'Madrid'), to=(217, 'Panamá')), _doc(3, 1530, frm=(284, 'Madrid')),
            _doc(4, 1530), _doc(5, 1440, frm=(284, 'Madrid'), to=(217, 'Panamá')), _doc(6, 1530, typ='Poder', frm=(284, 'Madrid'), to=(217, 'Panamá')),
            _doc(7, 1600, frm=(284, 'Madrid'), to=(999, 'Acla')), _doc(8, 1600, to=(217, 'Panamá'))]
    edges, st, lines = AG.letters(docs, {284: 0, 217: 5})
    assert edges == {(0, 5): {'n': 2, 'q': [0, 0, 2, 0, 0, 0, 0, 0, 0, 0], 'docs': [1, 2]},
                     (0, AG.NO_PLACE): {'n': 1, 'q': [0, 0, 0, 1, 0, 0, 0, 0, 0, 0], 'docs': [3]}}     # only the place of writing: a point, no arc
    assert st['points_place_of_issue_only'] == 1
    assert st['letters'] == 6 and st['out_of_period'] == 1 and st['both_places'] == 3 and st['arcs'] == 2
    assert st['only_place_of_issue'] == 1 and st['only_place_of_reception'] == 1 and st['no_place'] == 1 and st['both_places_not_on_globe'] == 1
    assert len(lines) == 6 and sum(1 for x in lines if x['arc']) == 2


def test_apply_adds_rows_members_strict_figures_and_letters():
    html, D0 = _page()
    dec = AG.decide(PLACES_T, D0)
    docs = [_doc(1, 1520, frm=(284, 'Madrid'), to=(217, 'Panamá'), persons=[(1, 'El Rey', 'sender', 'Emisor'), (2, 'Pedrarias', 'addressee', 'Destinatario')]),
            _doc(2, 1521, frm=(285, 'Sevilla'), to=(284, 'Madrid')), _doc(3, 1699, typ='Poder'), _doc(4, 1522, frm=(217, 'Panamá'))]
    ment = [(1, 284), (1, 217), (2, 285), (2, 284), (3, 217), (3, 217), (3, 999)]
    out, shard, lists, rep, maps = AG.apply(html, dec, ment, docs, all_place_mentions=7)
    D, STR, ND = AG._const(out, 'D')[0], AG._const(out, 'STR')[0], AG._const(out, 'ND')[0]
    assert D['slugs'][-1] == 'artempire' and D['entries'][-1] == [['artempire', 'ArtEmpire']]
    assert 'STR.mx = new Set(STR.mx);' in out and '// documents, see https://example.org/x' in out      # the rest of the page is untouched
    madrid = D['rows'][0]
    assert madrid[9] == 7 and madrid[3][2] == 7 and madrid[4] == 2 and madrid[12][-1] == [1, [0, 0, 2, 0, 0, 0, 0, 0, 0, 0]]
    m_idx = madrid[14][1][0]
    assert madrid[14] == [[0, 3], [m_idx, AG.DOC_SHARD]] and D['rows'][m_idx][15] == 1 and D['rows'][m_idx][7] == 'r'
    assert ND[0] == 7 and ND[m_idx] is None and len(ND) == len(D['rows'])
    # Seville was placed by inference (code n, no strict mention): the ArtEmpire mention is its first strict one
    assert STR['o']['3'] == [1, [0, 0, 1, 0, 0, 0, 0, 0, 0, 0], [[1, [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]]], 1, []] and ND[3] == [4, 1]
    pan = maps['row_of'][217]
    assert D['rows'][pan][:3] == ['Panamá', 9.007, -79.486] and D['rows'][pan][9] == 3 and D['rows'][pan][3] == [0, 0, 1, 0, 0, 0, 0, 0, 0, 2]
    assert D['rows'][pan][11] == 'c' and D['extra'][str(pan)][0] == 'city' and len(D['rows'][pan]) == 14 and ND[pan] == 2
    assert 999 not in maps['row_of'] and D['mentions'] == 18 + 6 and rep['page']['mentions'] == 6
    assert abs(D['share'] - round(24 / (18 / 0.9 + 7), 4)) < 1e-9
    # letters: Madrid -> Panamá is a new arc, Sevilla -> Madrid joins nothing (the old arc runs the other way)
    new = [e for e in D['letters'] if e[2][0][0] == 1]
    assert sorted((e[0], e[1]) for e in new) == [(0, pan), (3, 0), (pan, -1)] and D['lstats']['letters'] == 13 and D['lstats']['in_edges'] == 3
    assert D['lstats']['writing_only'] == 1 and 'solo:e[1]<0' in out and all(a not in out or a in b for a, b in AG.PAGE_PATCHES)
    key = next(e[3][0] for e in new if e[1] == pan)
    assert lists[key] == [['Doc 1', '1520-01-01', 1520, 'El Rey', 'Pedrarias', 1, AG.DOC_URL.format(1)]]
    assert [r[1] for r in shard[str(pan)]] == ['Doc 1', 'Doc 3'] and shard[str(pan)][1][8] == 2 and shard[str(pan)][0][6] == 'letter'
    assert shard[str(m_idx)][0][0] == AG.doc_key(1)


def test_model_point_of_the_same_name_is_linked_to_the_new_point():
    html, D0 = _page()
    dec = AG.decide(PLACES_T, D0)
    model = {'rows': [['ml2:1', 'Nombre de Dios', 9.6, -79.47, 'c', 12, 3, [0] * 10, [['Nombre de Dios', 12, 'es']], [0], -1, 0, 0, 1, 'p', 0],
                      ['ml2:2', 'Madrid', 40.4, -3.7, 'c', 50, 9, [0] * 10, [], [0], 0, 0, 0, 0, 'p', 0]]}
    _, _, _, rep, maps = AG.apply(html, dec, [(1, 218)], [_doc(1, 1520, typ='Poder')], model_points=model)
    assert model['rows'][0][10] == maps['row_of'][218] and model['rows'][1][10] == 0
    assert rep['model_points_linked'][0][:3] == ['ml2:1', 'Nombre de Dios', 'Nombre de Dios']


def test_module_is_registered_with_its_licence():
    from ratlas.collections import discover
    m = discover()['artempire'].module
    assert (m.LICENCE, m.TIER, m.RENASCOR_IDS) == ('LicenseRef-CC-BY-NC-unversioned', 'T2', ['artempire'])
