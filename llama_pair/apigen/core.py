"""Prompt and reference-based call scoring; no model or network dependency."""
from collections import Counter
import json
import re
import unicodedata

VERSION = 'apigen_calls_v1'
INSTRUCTION = (
    'Select the function calls needed to answer the query using the available tools. '
    'Return only a JSON object with the key "tool_calls", containing a list of objects '
    'with keys "name" and "arguments". Use the exact tool names and the specified '
    'argument types. Do not execute the tools or answer the query yourself. '
    'If no tool is appropriate, return {"tool_calls": []}.'
)


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def query_key(query):
    return ' '.join(unicodedata.normalize('NFKC', query).casefold().split())


def normalize_row(row):
    query = row['query']
    if not isinstance(query, str) or not query.strip():
        raise ValueError('empty_query')
    # Some exports JSON-encode the query as well as tools/answers.
    try:
        decoded = json.loads(query)
        if isinstance(decoded, str):
            query = decoded
    except (ValueError, TypeError):
        pass
    tools = json.loads(row['tools']) if isinstance(row['tools'], str) else row['tools']
    calls = json.loads(row['answers']) if isinstance(row['answers'], str) else row['answers']
    if not isinstance(tools, list) or not tools:
        raise ValueError('invalid_tools')
    names = [t.get('name') for t in tools if isinstance(t, dict)]
    if len(names) != len(tools) or any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
        raise ValueError('invalid_tool_names')
    validate_calls(calls)
    if any(c['name'] not in names for c in calls):
        raise ValueError('reference_tool_not_available')
    dumps(tools); dumps(calls)
    return dict(id=int(row['id']), query=query, tools=tools, calls=calls)


def prompt(row):
    # Plain completion template: identical for both base models and later SFT.
    return (f'### Instruction\n{INSTRUCTION}\n\n### Available tools\n{dumps(row["tools"])}'
            f'\n\n### Query\n{row["query"]}\n\n### Response\n')


def target(row):
    return dumps({'tool_calls': row['calls']})


def validate_calls(calls):
    if not isinstance(calls, list):
        raise ValueError('tool_calls_not_list')
    for call in calls:
        if not isinstance(call, dict) or set(call) != {'name', 'arguments'}:
            raise ValueError('invalid_call_keys')
        if not isinstance(call['name'], str) or not call['name'] or not isinstance(call['arguments'], dict):
            raise ValueError('invalid_call_types')
    return calls


def strict_json(text):
    def reject_constant(value):
        raise ValueError('nonfinite_json')
    def no_duplicate_keys(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError('duplicate_json_key')
            obj[key] = value
        return obj
    return json.loads(text, parse_constant=reject_constant, object_pairs_hook=no_duplicate_keys)


def parse_response(text):
    obj = strict_json(text.strip())
    if not isinstance(obj, dict) or set(obj) != {'tool_calls'}:
        raise ValueError('invalid_response_keys')
    return validate_calls(obj['tool_calls'])


def first_json(text):
    """Recover the FIRST syntactically complete JSON value, never consult the gold."""
    decoder = json.JSONDecoder()
    for i, char in enumerate(text):
        if char not in '{[':
            continue
        try:
            _, end = decoder.raw_decode(text[i:])
            candidate = text[i:i+end]
            # Duplicate keys and non-finite numbers remain invalid.
            strict_json(candidate)
            return candidate
        except (ValueError, TypeError):
            continue
    return None


def completed_response(text):
    """Reference-independent stop: a whole top-level JSON value, or a closed fence."""
    value = text.strip()
    if value.startswith('```'):
        match = re.fullmatch(r'```(?:json)?\s*([\s\S]*?)\s*```', value, flags=re.I)
        if not match:
            return False
        value = match.group(1)
    try:
        obj = strict_json(value)
        return isinstance(obj, (dict, list))
    except (ValueError, TypeError):
        return False


def canonical(value):
    # JSON object order is irrelevant; list order and string contents matter.
    # JSON numbers 1 and 1.0 are equivalent, but True and 1 are distinct.
    if isinstance(value, bool):
        return ('bool', value)
    if isinstance(value, (int, float)):
        return ('number', value)
    if isinstance(value, dict):
        return ('object', tuple(sorted((k, canonical(v)) for k, v in value.items())))
    if isinstance(value, list):
        return ('array', tuple(canonical(v) for v in value))
    return (type(value).__name__, value)


def call_multiset(calls):
    return Counter(canonical(c) for c in calls)


def score(text, reference, tools):
    result = dict(strict_json=False, valid_call_format=False, exact=False,
                  ordered_exact=False, names_exact=False, all_names_available=False,
                  recovered_exact=False, error=None)
    try:
        strict_json(text.strip())
        result['strict_json'] = True
        calls = parse_response(text)
        result.update(valid_call_format=True,
                      exact=call_multiset(calls) == call_multiset(reference),
                      ordered_exact=canonical(calls) == canonical(reference),
                      names_exact=Counter(c['name'] for c in calls) == Counter(c['name'] for c in reference),
                      all_names_available=all(c['name'] in {t['name'] for t in tools} for c in calls))
    except (ValueError, TypeError) as exc:
        result['error'] = str(exc).split('\n')[0][:120]
    extracted = first_json(text)
    if extracted is not None:
        try:
            result['recovered_exact'] = call_multiset(parse_response(extracted)) == call_multiset(reference)
        except (ValueError, TypeError):
            pass
    return result


def summarize(predictions):
    n = len(predictions)
    keys = ('strict_json', 'valid_call_format', 'exact', 'ordered_exact', 'names_exact',
            'all_names_available', 'recovered_exact')
    out = dict(examples=n, counts={k: sum(p['score'][k] for p in predictions) for k in keys})
    out['rates'] = {k: v/n if n else None for k, v in out['counts'].items()}
    out['stop_reasons'] = dict(Counter(p['stop_reason'] for p in predictions))
    out['mean_generated_tokens'] = sum(p['generated_tokens'] for p in predictions)/n if n else None
    out['by_reference_calls'] = {}
    for label, keep in [('zero', lambda k:k==0), ('one', lambda k:k==1), ('multiple', lambda k:k>1)]:
        rows = [p for p in predictions if keep(p['reference_calls'])]
        out['by_reference_calls'][label] = dict(examples=len(rows), exact=sum(p['score']['exact'] for p in rows),
                                               names_exact=sum(p['score']['names_exact'] for p in rows))
    return out
