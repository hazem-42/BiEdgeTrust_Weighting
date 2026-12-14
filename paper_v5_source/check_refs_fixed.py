"""
check_refs_fixed.py -- Brace-balanced Crossref DOI checker for references.bib.

Fixes the naive regex bug in check_refs.py (r'@\\w+\\{([^,]+),(.*?)\\n\\}') that can
span across entries and pair a key with a later entry's DOI whenever a BibTeX
entry has an indented closing brace or non-standard line ending.

Run offline self-test:
    python check_refs_fixed.py --selftest paper_v5_source/references.bib
Run live DOI check (on a machine with internet):
    python check_refs_fixed.py paper_v5_source/references.bib
"""
import re
import sys
import json
import urllib.request
import urllib.parse


def parse_bibtex_entries(bib_text: str):
    """Brace-balanced BibTeX entry parser returning list of (key, body)."""
    entries = []
    i = 0
    n = len(bib_text)
    while i < n:
        at = bib_text.find("@", i)
        if at == -1:
            break
        m = re.match(r"@([A-Za-z]+)\s*([{(])", bib_text[at:])
        if not m:
            i = at + 1
            continue
        open_ch = m.group(2)
        close_ch = "}" if open_ch == "{" else ")"
        start = at + m.end()
        depth = 1
        j = start
        in_quotes = False
        while j < n and depth > 0:
            ch = bib_text[j]
            if ch == '"' and (j == 0 or bib_text[j - 1] != "\\"):
                in_quotes = not in_quotes
            elif not in_quotes:
                if ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
            j += 1
        raw_inner = bib_text[start:j - 1]
        comma = raw_inner.find(",")
        if comma != -1:
            key = raw_inner[:comma].strip()
            body = raw_inner[comma + 1:]
            if key.lower() not in ("preamble", "string", "comment"):
                entries.append((key, body))
        i = j
    return entries


def extract_field(body: str, field_name: str) -> str:
    """Brace- and quote-aware field extractor inside a single BibTeX entry."""
    m = re.search(r"(?:^|[,\s])" + re.escape(field_name) + r"\s*=\s*", body, re.IGNORECASE | re.S)
    if not m:
        return ""
    pos = m.end()
    while pos < len(body) and body[pos].isspace():
        pos += 1
    if pos >= len(body):
        return ""
    if body[pos] == "{":
        depth = 1
        p = pos + 1
        while p < len(body) and depth > 0:
            if body[p] == "{":
                depth += 1
            elif body[p] == "}":
                depth -= 1
            p += 1
        return body[pos + 1:p - 1].strip()
    if body[pos] == '"':
        p = pos + 1
        while p < len(body) and not (body[p] == '"' and body[p - 1] != "\\"):
            p += 1
        return body[pos + 1:p].strip()
    p = pos
    while p < len(body) and body[p] not in ",\n\r":
        p += 1
    return body[pos:p].strip()


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", re.sub(r"\\[a-z]+|[{}$]", "", s.lower()))


def selftest(bib_path: str):
    bib_text = open(bib_path, encoding="utf-8").read()
    entries = parse_bibtex_entries(bib_text)
    print(f"[SELFTEST] Parsed {len(entries)} entries from {bib_path}.")
    # Stress test indented closing brace bug that breaks check_refs.py
    synthetic = (
        "@book{noDoiIndented,\n  author={A. Author},\n  title={No DOI Book}\n  }\n\n"
        "@article{hasDoiSecond,\n  author={B. Author},\n  title={Second Paper},\n  doi={10.1234/real}\n}\n"
    )
    syn_entries = parse_bibtex_entries(synthetic)
    assert len(syn_entries) == 2
    assert extract_field(syn_entries[0][1], "doi") == ""
    assert extract_field(syn_entries[1][1], "doi") == "10.1234/real"
    print("[SELFTEST PASSED] Indented closing brace does NOT steal adjacent DOI.")
    for k, b in entries:
        doi = extract_field(b, "doi")
        print(f"  {k:26s} | doi={doi or '(none)'}")


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--selftest":
        path = sys.argv[2] if len(sys.argv) > 2 else "paper_v5_source/references.bib"
        selftest(path)
        return

    bib_path = sys.argv[1] if len(sys.argv) > 1 else "references.bib"
    bib_text = open(bib_path, encoding="utf-8").read()
    entries = parse_bibtex_entries(bib_text)
    bad = 0
    for key, body in entries:
        doi = extract_field(body, "doi")
        if not doi:
            print(f"NO DOI   {key}: verify manually")
            continue
        url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "refcheck-fixed/1.0"})
            d = json.load(urllib.request.urlopen(req, timeout=30))["message"]
        except Exception as e:
            print(f"DEAD     {key}: {doi} ({e})")
            bad += 1
            continue
        ct = norm(d.get("title", [""])[0])
        bt = norm(extract_field(body, "title"))
        yr = str((d.get("issued", {}).get("date-parts") or [[None]])[0][0])
        issues = []
        if ct[:40] != bt[:40]:
            issues.append("title: " + d.get("title", [""])[0])
        yr_bib = extract_field(body, "year")
        if yr_bib and yr != yr_bib:
            issues.append(f"year {yr}")
        vol = extract_field(body, "volume")
        if vol and d.get("volume") and vol != d["volume"]:
            issues.append(f"volume {d['volume']}")
        pg = extract_field(body, "pages").split("-")[0]
        if pg and d.get("page") and pg != d["page"].split("-")[0]:
            issues.append(f"pages {d['page']}")
        print(("MISMATCH " if issues else "OK       ") + key + (": " + "; ".join(issues) if issues else ""))
        bad += int(bool(issues))
    print("problems:", bad)


if __name__ == "__main__":
    main()
