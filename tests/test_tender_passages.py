from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from tenderloom.tender_passages.extract import resolve_aliases
from tenderloom.tender_passages.service import compile_index, retrieve
from tenderloom.model import ContractError, Request
from tests.fixture import Base, QUERY, REGISTRY, SAMPLE


class TestRetrieval(Base):
    def test_query_hits_curated_seed(self):
        self.publish()
        view = self.desk.catalog.read()
        hits = retrieve(view, Request.parse(QUERY))
        self.assertIn('first', {entry.key for entry in hits})
        self.assertTrue(all(hit.relevance > 0 for hit in hits))

    def test_empty_request_distinct_from_dirty_row(self):  # TRAP-43
        self.publish()
        self.assertEqual(retrieve(self.desk.catalog.read(), Request('', 12000)), [])

    def test_index_never_scores_unavailable_keys(self):
        self.publish()
        state = self.desk.catalog.read()
        hidden = replace(state, rows={'first':state.rows['first']})
        hits = retrieve(hidden, Request.parse(QUERY))
        self.assertEqual([hit.key for hit in hits], ['first'])

    def test_dictionary_cycle_keeps_active_generation(self):
        self.publish()
        with self.assertRaisesRegex(ContractError, 'ALIAS_CYCLE'):
            self.desk.catalog.promote({'expected_epoch':1,'policy':{'aliases':{'x':'y','y':'x'}}})
        self.assertEqual(self.desk.catalog.read().version, 1)

    def test_order_of_index_input_preserves_scores(self):
        self.publish()
        baseline = self.desk.catalog.read()
        shuffled = dict(reversed(list(baseline.rows.items())))
        rebuilt = compile_index(shuffled, baseline.policy, {}, set(shuffled))
        query = Request.parse(QUERY)
        define = lambda entries: {hit.key: round(hit.relevance, 12) for hit in entries}
        self.assertEqual(define(retrieve(baseline, query)), define(retrieve(replace(baseline, index=rebuilt), query)))

    def test_upstream_dictionary_replacement(self):  # TRAP-54
        self.publish()
        before = self.desk.catalog.read()
        query = Request.parse(QUERY)
        self.assertTrue(retrieve(before, query))
        self.desk.catalog.promote({'expected_epoch': 1, 'policy': {'aliases': {QUERY['query']:'unmatched query'}}})
        after = self.desk.catalog.read()
        self.assertEqual(after.version, 2)
        self.assertEqual(retrieve(after, replace(query, facets={})), [])

    def test_excerpt_has_original_offsets(self):  # TRAP-45

        from tenderloom.tender_passages.extract import sections
        original = '中文。  ＡＢ设备校验。\n  第三句！'
        spans = list(sections(original))
        self.assertEqual([original[a:b] for a,b,_ in spans], ['中文。','ＡＢ设备校验。','第三句！'])
        self.assertIn('ab设备', str(spans[1][2]))


def topic_record(key, title, body, group):
    return {'key':key,'revision':1,'title':title,'body':body,'region':'central','group':group,
            'roles':[],'tags':[title],'facets':{},'starts':11000,'ends':14700,
            'attributes':{'clock':{'observed_at':11990,'value':0.9,'slot_at':12400},
                          'clearance':'release-main'}}


def two_topic_registry():
    return {'expected_epoch':0,'operator':'duty-desk',
            'records':[topic_record('colour','布面色差与灯箱检验补遗',
                                    '布面色差与灯箱检验补遗。对色样必须在指定光源下与封存色卡逐片比对。','colour'),
                       topic_record('recheck','复检周期说明','需要复检吗。按排期送检。','samples')],
            'policy':REGISTRY['policy']}


def ranked(hits):
    return sorted(hits, key=lambda hit: (-hit.relevance, hit.key))


class TestFollowupExpansion(Base):
    def test_alias_inside_long_sentence_matches_canonical(self):  # TRAP-55
        self.publish()
        view = self.desk.catalog.read()
        bare = retrieve(view, Request.parse({'query':'对色容差','at':12000}))
        long = retrieve(view, Request.parse({'query':'请问对色容差如何执行','at':12000}))
        self.assertEqual({hit.key for hit in long}, {hit.key for hit in bare})
        self.assertEqual([hit.key for hit in ranked(long)], [hit.key for hit in ranked(bare)])
        top = ranked(long)[0]
        self.assertEqual(view.rows[top.key]['body'][top.evidence[0]['begin']:top.evidence[0]['end']],
                         '布面色差批次抽检说明。')

    def test_out_of_vocabulary_words_stay_literal(self):  # TRAP-55
        self.publish()
        view = self.desk.catalog.read()
        self.assertEqual(retrieve(view, Request.parse({'query':'请问如何执行','at':12000})), [])
        aliases = {'对色容差':'布面色差'}
        self.assertEqual(resolve_aliases('请问对色容差如何执行', aliases), '请问布面色差如何执行')
        self.assertEqual(resolve_aliases('对色容差', aliases), '布面色差')
        self.assertEqual(resolve_aliases('请问如何执行', aliases), '请问如何执行')
        self.assertEqual(resolve_aliases('对色容差对色容差', aliases), '布面色差布面色差')

    def test_topic_change_ignores_stale_follow_up(self):  # TRAP-56
        self.publish()
        view = self.desk.catalog.read()
        define = lambda req: {hit.key: round(hit.relevance, 12) for hit in retrieve(view, Request.parse(req))}
        stale = define({'query':'那布面色差需要复检吗','follow_up':'外箱标签邮寄要求','at':12000})
        clean = define({'query':'那布面色差需要复检吗','at':12000})
        self.assertEqual(stale, clean)
        self.assertTrue(stale)
        self.assertNotIn('unrelated', stale)

    def test_alias_in_question_marks_topic_change(self):  # TRAP-56
        self.publish()
        view = self.desk.catalog.read()
        define = lambda req: {hit.key: round(hit.relevance, 12) for hit in retrieve(view, Request.parse(req))}
        stale = define({'query':'那对色容差怎么算','follow_up':'外箱标签邮寄要求','at':12000})
        clean = define({'query':'那对色容差怎么算','at':12000})
        self.assertEqual(stale, clean)
        self.assertNotIn('unrelated', stale)

    def test_follow_up_terms_do_not_outrank_main_question(self):  # TRAP-57
        self.desk.catalog.promote(two_topic_registry())
        view = self.desk.catalog.read()
        followup = {'query':'那需要复检吗','follow_up':'对色容差','at':12000}
        hits = ranked(retrieve(view, Request.parse(followup)))
        self.assertEqual([hit.key for hit in hits], ['colour'])
        top = hits[0]
        spans = [view.rows[top.key]['body'][piece['begin']:piece['end']] for piece in top.evidence]
        self.assertEqual(spans, ['布面色差与灯箱检验补遗。'])
        standalone = ranked(retrieve(view, Request.parse({'query':'那需要复检吗','at':12000})))
        self.assertEqual(standalone[0].key, 'recheck')

    def test_follow_up_context_alias_in_long_sentence(self):  # TRAP-57
        self.desk.catalog.promote(two_topic_registry())
        view = self.desk.catalog.read()
        request = {'query':'那需要复检吗','follow_up':'请问对色容差如何执行','at':12000}
        hits = ranked(retrieve(view, Request.parse(request)))
        self.assertEqual([hit.key for hit in hits], ['colour'])

    def test_same_input_rerun_is_stable_across_processes(self):  # TRAP-58
        root = Path(__file__).resolve().parents[1]
        snippet = ('import json,sys\n'
                   f'sys.path.insert(0,{str(root/"src")!r})\n'
                   'from tenderloom.flow import Desk\n'
                   'home,registry,query = sys.argv[1:4]\n'
                   'desk = Desk(home)\n'
                   'with open(registry) as stream: desk.catalog.promote(json.load(stream))\n'
                   'with open(query) as stream: result = desk.find(json.load(stream))\n'
                   'print(json.dumps(result,ensure_ascii=False,sort_keys=True))\n')
        request = {'query':'那需要复检吗','follow_up':'对色容差','at':12000,'limit':4}
        outputs = []
        with tempfile.TemporaryDirectory() as scratch:
            registry = Path(scratch,'registry.json')
            registry.write_text(json.dumps(two_topic_registry(),ensure_ascii=False))
            query = Path(scratch,'query.json')
            query.write_text(json.dumps(request,ensure_ascii=False))
            for seed in ('0','1'):
                home = Path(scratch,f'home-{seed}')
                env = dict(os.environ, PYTHONHASHSEED=seed)
                run = subprocess.run([sys.executable,'-I','-c',snippet,str(home),str(registry),str(query)],
                                     capture_output=True,text=True,env=env,cwd=root,timeout=60)
                self.assertEqual(run.returncode, 0, run.stderr)
                outputs.append(run.stdout)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(json.loads(outputs[0])['items'][0]['key'], 'colour')
