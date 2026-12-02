"""Explicit prompt-specific SPARQL sets; entity existence alone never verifies an answer."""
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from .core import normalize

ENDPOINT = 'https://query.wikidata.org/sparql'


def query_for(rule):
    kind, qid = rule['relation'], rule['entity']
    if not re.fullmatch(r'Q[1-9][0-9]*', qid):
        raise ValueError('Invalid entity ID')
    if kind == 'instance_of':
        pattern = f'?item wdt:P31/wdt:P279* wd:{qid} .'
    elif kind == 'country_in_continent':
        pattern = f'?item wdt:P31/wdt:P279* wd:Q6256; wdt:P30 wd:{qid} .'
    else:
        raise ValueError('Unsupported relation')
    return ('SELECT DISTINCT ?item ?itemLabel ?alias WHERE { ' + pattern +
            ' OPTIONAL { ?item skos:altLabel ?alias FILTER(LANG(?alias) = "en") } '
            'SERVICE wikibase:label { bd:serviceParam wikibase:language "en". } }')


def fetch_set(rule, destination):
    query = query_for(rule)
    req = Request(ENDPOINT + '?' + urlencode({'query': query, 'format': 'json'}), headers={'User-Agent': 'CS571-Part3/1.0 (academic research)', 'Accept': 'application/sparql-results+json'})
    with urlopen(req, timeout=60) as response:
        raw = response.read()
    data = json.loads(raw)
    entities = {}
    for row in data['results']['bindings']:
        qid = row['item']['value'].rsplit('/', 1)[-1]
        if not re.fullmatch(r'Q[1-9][0-9]*', qid):
            raise ValueError('Unexpected entity identifier')
        entry = entities.setdefault(qid, set())
        for field in ('itemLabel', 'alias'):
            value = row.get(field, {}).get('value', '')
            if value and value != qid:
                entry.add(value)
    result = {'source': ENDPOINT, 'retrieved_at': datetime.now(timezone.utc).isoformat(), 'query': query, 'rule': rule, 'response_sha256': hashlib.sha256(raw).hexdigest(), 'entities': {k: sorted(v) for k, v in sorted(entities.items())}}
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        json.dump(result, handle, indent=2)
    path.with_suffix('.response.json').write_bytes(raw)
    return result


def verify(candidates, cached_set):
    if cached_set is None:
        return {c['id']: None for c in candidates}
    labels = {normalize(label) for labels in cached_set['entities'].values() for label in labels}
    # Missing in a KB is unknown, not an assertion of factual falsehood.
    return {c['id']: True if normalize(c['answer']) in labels else None for c in candidates}
