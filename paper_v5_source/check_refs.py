"""Check every DOI in references.bib against Crossref. Run on a machine with internet:
    python3 check_refs.py references.bib
Flags DOIs that do not resolve and entries whose title, year, volume or first page disagree."""
import re, sys, json, urllib.request, urllib.parse
bib = open(sys.argv[1] if len(sys.argv) > 1 else 'references.bib', encoding='utf-8').read()
entries = re.findall(r'@\w+\{([^,]+),(.*?)\n\}', bib, re.S)
def field(body, name):
    m = re.search(name + r'\s*=\s*\{(.*)\}\s*,?\s*$', body, re.M)
    return m.group(1).strip() if m else ''
def norm(s): return re.sub(r'[^a-z0-9]', '', re.sub(r'\\[a-z]+|[{}$]', '', s.lower()))
bad = 0
for key, body in entries:
    doi = field(body, 'doi')
    if not doi:
        print(f'NO DOI   {key}: verify manually'); continue
    url = 'https://api.crossref.org/works/' + urllib.parse.quote(doi)
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'refcheck/1.0'}), timeout=30))['message']
    except Exception as e:
        print(f'DEAD     {key}: {doi} ({e})'); bad += 1; continue
    ct = norm(d.get('title', [''])[0]); bt = norm(field(body, 'title'))
    yr = str((d.get('issued', {}).get('date-parts') or [[None]])[0][0])
    issues = []
    if ct[:40] != bt[:40]: issues.append('title: ' + d.get('title', [''])[0])
    if field(body, 'year') and yr != field(body, 'year'): issues.append(f'year {yr}')
    vol = field(body, 'volume')
    if vol and d.get('volume') and vol != d['volume']: issues.append(f"volume {d['volume']}")
    pg = field(body, 'pages').split('-')[0]
    if pg and d.get('page') and pg != d['page'].split('-')[0]: issues.append(f"pages {d['page']}")
    print(('MISMATCH ' if issues else 'OK       ') + key + (': ' + '; '.join(issues) if issues else ''))
    bad += bool(issues)
print('problems:', bad)
