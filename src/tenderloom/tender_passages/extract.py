from collections import Counter
from math import sqrt
import re

from ..model import Candidate
from .contracts import normalized


FOLLOWUPS = ('那', '这', '其', '上述', 'what about', 'and ', '之后', '需要')

# 追问模式下当前问句自身的词相对上文主问词的权重；主问词指定段落，追问词只做微调。
FOLLOWUP_TERM_WEIGHT = 0.4


def tokens(value):
    result = []
    for run in re.findall(r'[^\W_]+', normalized(value)):
        if '\u3400' <= run[0] <= '\u9fff':
            result.extend(run[i:i+2] for i in range(len(run)-1))
            if len(run) == 1:
                result.append(run)
        else:
            result.append(run)
    return result


def sections(body):
    for match in re.finditer(r'[^\n。！？.!?；;]+[。！？.!?；;]?', body):
        value = match.group(0).strip()
        if not value:
            continue
        begin = match.start() + len(match.group(0)) - len(match.group(0).lstrip())
        end = begin + len(value)
        yield begin, end, dict(Counter(tokens(value)))


def build(rows, policy, previous, changed):
    paragraphs = {}
    for key, document in rows.items():
        spans = list(sections(document['body']))[:150]
        paragraphs[key] = {'sections': spans, 'caption': sorted(set(tokens(document['title'])))}
    return {'paragraphs': paragraphs, 'aliases': policy.aliases, 'limit': policy.term_cap}


def resolve_aliases(value, aliases):
    # 长句中的已知别名识别为规范词，词表外内容原样保留；单趟左扫、长词优先，结果确定。
    if not value or not aliases:
        return value
    sources = sorted(aliases, key=lambda source: (-len(source), source))
    resolved = []
    position = 0
    while position < len(value):
        for source in sources:
            if value.startswith(source, position):
                resolved.append(aliases[source])
                position += len(source)
                break
        else:
            resolved.append(value[position])
            position += 1
    return ''.join(resolved)


def establishes_topic(question, resolved, aliases):
    # 问句自带词表内主题（命中别名或已含规范词）视为换题，旧追问不再参与。
    if resolved != question:
        return True
    return any(target in resolved for target in aliases.values())


def dot(probe, terms):
    if not probe or not terms:
        return 0.0
    overlap = sum(weight*min(1, terms.get(token, 0)) for token, weight in probe.items())
    return overlap / sqrt(sum(probe.values()) * sum(terms.values()))


def expand(index, request):
    aliases = index['aliases']
    question = normalized(request.query)
    resolved = resolve_aliases(question, aliases)
    query_terms = tokens(resolved)[:index['limit']]
    context_terms = ()
    context = normalized(request.follow_up)
    if context and question.startswith(FOLLOWUPS) and not establishes_topic(question, resolved, aliases):
        context_terms = tokens(resolve_aliases(context, aliases))[:index['limit']]
    if not context_terms:
        return dict.fromkeys(query_terms, 1), frozenset()
    wanted = {}
    for token in query_terms:
        wanted[token] = FOLLOWUP_TERM_WEIGHT
    for token in context_terms:
        wanted[token] = 1.0
    return wanted, frozenset(context_terms)


def agreement(wanted, sentence, prior):
    raw = dot(wanted,sentence)
    if raw == 0 and prior < .65:
        return 0, 0
    remaining = wanted.keys() & sentence.keys()
    distinct = len(remaining)
    weight = .73*raw + .19*prior + .08*distinct/len(wanted)
    return weight, distinct


def avoid_repeated_spans(candidates):
    cuts, emitted = [], set()
    for weight, begin, finish, overlap, terms in sorted(candidates,key=lambda part:(-part[0],part[1])):
        signature = tuple(sorted(terms.items()))
        if signature in emitted:
            continue
        emitted.add(signature)
        cuts.append({'type':'passage','begin':begin,'end':finish,'match':round(weight,6),'matched_terms':overlap})
        if len(cuts) == 2:
            return tuple(cuts)
    return tuple(cuts)


def query(index, rows, request):
    wanted, anchor = expand(index, request)
    if not wanted:
        return []
    matches = []
    for key, entry in index['paragraphs'].items():
        if key not in rows:
            continue
        possible = []
        prior = len(wanted.keys() & set(entry['caption'])) / len(wanted)
        for start, end, sentence in entry['sections']:
            if anchor and anchor.isdisjoint(sentence):
                continue
            score, matched = agreement(wanted,sentence,prior)
            if score:
                possible.append((score,start,end,matched,sentence))
        if not possible:
            continue
        citations = avoid_repeated_spans(possible)
        support = max(fragment[0] for fragment in possible)
        matches.append(Candidate(key,rows[key],support,citations,source='passages'))
    return matches
