"""Letters of Catherine de Médicis (ratlas.collections.lettres_catherine_de_medicis): the page, the edition's table and its repaired place identifiers."""
from ratlas import artempire_globe as AG
from ratlas.collections import lettres_catherine_de_medicis as M

HTML = '''<section><article><h2 id='640315.LCM10.SENS'>x</h2><strong> À MONSIEUR DU FERRIER.</strong><discours loc="CathMed" date="1564—15mars">
<p>Texte <rs type="passage-pouvoir">que <rs type="personne-pouvoir">Monsieur de Rennes</rs></rs> dit.</p></discours></article>
<article><h2 id='650109.LCM02.NARB'>x</h2><strong> AU ROY.</strong><discours date="1565—9janvier"><p>a</p></discours></article>
<article><h2 id='650110.LCM02.NARB'>x</h2><strong> AU ROY.</strong><discours date="1565—10janvier"><p>a</p></discours></article>
<article><h2 id='650111.LCM02.NARB'>x</h2><strong> À MONSIEUR DE LIMOGES.</strong><discours date="1565—11janvier"><p>a</p></discours></article>
<article><h2 id='650200.LCM02.SL'>x</h2><strong> AU ROY.</strong><discours date="1565—Février"><p>a</p></discours></article></section>'''
TABLE = '''id lettre,lieu,id wikidata lieu,destinataire(s),destinataire 1,id wikidata destinataire 1,destinataire 2,id wikidata destinataire 2
640315.LCM10.SENS,Sens,Q212420,À M. du Ferrier,Arnaud du Ferrier,Q691362,,
650109.LCM02.NARB,Narbonne,Q6555,Au Roy,Charles IX,Q134309,,
650110.LCM02.NARB,[Narbonne],Q6556,Au Roy,Charles IX,Q134309,,
650200.LCM02.SL,sl- sans lieu,,Au Roy,,-,,
'''
WD = {'Q212420': {'name': 'Sens', 'coord': [48.197, 3.283], 'instance_of': ['Q484170']}, 'Q6555': {'name': 'Narbonne', 'coord': [43.185, 3.004], 'instance_of': ['Q484170']},
      'Q6556': {'name': '1465', 'coord': None, 'instance_of': ['Q3186692']}, 'Q691362': {'name': 'Arnaud du Ferrier', 'coord': None, 'instance_of': ['Q5']},
      'Q134309': {'name': 'Charles IX de France', 'coord': None, 'instance_of': ['Q5']}}


def test_letters_places_and_addressees():
    docs, rep = M.read_letters(HTML, TABLE, dict(WD), {})
    by = {d['uid']: d for d in docs}
    assert [d['year'] for d in docs] == [1564, 1565, 1565, 1565, 1565] and by['640315.LCM10.SENS']['date'] == '1564-03-15' and by['650200.LCM02.SL']['date'] == '1565-02'
    assert by['640315.LCM10.SENS']['from'] == (212420, 'Sens') and by['640315.LCM10.SENS']['rs'] == [('personne-pouvoir', 'Monsieur de Rennes')]
    assert by['640315.LCM10.SENS']['persons'] == [('Q131552', 'Catherine de Médicis', 'sender', None), ('Q691362', 'Arnaud du Ferrier', 'addressee', 'Q691362')]
    # an identifier of the table that is not a place is replaced by the one the other letters of that spelling give
    assert by['650110.LCM02.NARB']['place_qid'] == 'Q6555' and rep['place_identifiers_replaced'] == [['650110.LCM02.NARB', '[Narbonne]', 'Q6556', 'Q6555', 'not a place on Wikidata']]
    # a letter the table does not list: the place of the letters of the same place code near in date, the address line as addressee
    d = by['650111.LCM02.NARB']
    assert d['place_qid'] == 'Q6555' and d['place_source'] == 'code' and d['persons'][1][:3] == (None, 'monsieur de limoges', 'addressee')
    assert by['650200.LCM02.SL']['from'] is None and by['650200.LCM02.SL']['persons'][1][1] == 'Roy'
    assert rep['with_place'] == 4 and rep['not_in_table'] == 1


def test_name_key_and_itinerary():
    assert M.name_key("D'Arles") == 'arles' and M.name_key('[Valence]') == 'ualence' and M.name_key('au Mont de Marsan') == 'montdemarsan'
    wd = dict(WD, Q1={'name': 'Far', 'coord': [10.0, 3.0], 'instance_of': []})
    docs = [{'uid': str(i), 'date': f'1565-01-{i + 10}', 'place_qid': q, 'from': (1, wd[q]['name'])} for i, q in enumerate(['Q6555', 'Q1', 'Q212420'])]
    assert [f[:5] for f in M.itinerary_flags(docs, wd)] == [['1', '1565-01-11', 'Far', 1, 'far']]


def test_page_step_takes_another_source():
    s = AG.Source(slug='x', entry=('x', 'X'), shard=66, letter_type='letter', key_prefix='cm')
    edges, st, _ = AG.letters([{'id': 0, 'type': 'letter', 'year': 1564, 'from': (5, 'Sens'), 'to': None}], {5: 7}, s.letter_type)
    assert list(edges) == [(7, AG.NO_PLACE)] and st['points_place_of_issue_only'] == 1 and AG.Source().slug == 'artempire'


def test_update_check_finds_new_and_changed_editions():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('atlas_update_check', Path(__file__).resolve().parents[1] / 'scripts' / 'atlas_update_check.py')
    U = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(U)
    line = lambda rid, t, w: {'renascor_id': rid, 'in_atlas': 'no', 'module': '', 'snapshot': 's', 'texts': t, 'words': w, 'data_format': 'tei'}
    old = {'a': line('a', '10', '100'), 'b': line('b', '5', '50'), 'gone': line('gone', '1', '1')}
    now = {'a': line('a', '10', '100'), 'b': line('b', '6', '70'), 'c': line('c', '3', '30'), 'd': line('d', '', '')}      # d: an entry without texts in the corpus
    rep = U.compare(now, old)
    assert [r['renascor_id'] for r in rep['new']] == ['c'] and [r['renascor_id'] for r in rep['changed']] == ['b'] and rep['gone'] == ['gone']


def test_decisions_by_hand_place_and_uncertain():
    cur = {'650109.LCM02.NARB': {'action': 'place', 'qid': 'Q9', 'name': 'Elsewhere', 'lat': '44.0', 'lon': '1.0'}, '640315.LCM10.SENS': {'action': 'uncertain'}}
    docs, rep = M.read_letters(HTML, TABLE, dict(WD), cur)
    by = {d['uid']: d for d in docs}
    assert by['650109.LCM02.NARB']['from'] == (9, 'Elsewhere') and by['650109.LCM02.NARB']['place_source'] == 'curation'
    assert by['640315.LCM10.SENS']['from'] == (212420, 'Sens') and by['640315.LCM10.SENS']['title'].endswith(M.UNCERTAIN) and len(rep['decided_by_hand']) == 2
