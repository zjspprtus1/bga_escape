#!/usr/bin/env python3
"""두 PDF(회로도 vs 블록다이어그램 등)의 전원 레일 / 디커플링 캡 구성이 같은지 비교.

사용:  python3 pdf_rail_compare.py schematic.pdf diagram.pdf [--ignore 100nF] [--rail-regex ...]

추출 항목 (PDF 안의 텍스트만 사용 -> 벡터 텍스트 PDF 필요, 스캔 이미지는 불가)
  - 레일 이름   : VDD 가 들어간 net 이름. ADC_/KDC_ 접두사, _CAP, _0 접미사는 정규화
  - 캡 값       : 4.7uF, 10UF, 100nF ... -> pF 단위 정수로 정규화
모드
  section : 레일마다 구간이 따로 있음(회로도). 캡을 가장 가까운 레일 이름에 할당
  shared  : 레일 목록 박스 하나 + 캡 뱅크 하나(블록도). 모든 캡이 모든 레일에 공통
  auto    : 레일 이름이 2번 이상 등장하면 section, 아니면 shared
"""
import argparse, re, sys, math
from collections import Counter, defaultdict
import pdfplumber

DEF_RAIL = r"[A-Z0-9_]*VDD[A-Z0-9_]*"
CAP_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*([pnuµμ])F$", re.I)
UNIT = {"p": 1, "n": 1e3, "u": 1e6, "µ": 1e6, "μ": 1e6}


def norm_rail(tok):
    t = tok.upper()
    t = re.sub(r"^(ADC|KDC)_", "", t)
    t = re.sub(r"_CAP(?=_|$)", "", t)
    t = re.sub(r"_\d+$", "", t)          # 끝의 _0 같은 인스턴스 접미사
    return t


def cap_pf(tok):
    m = CAP_RE.match(tok)
    if not m:
        return None
    return round(float(m.group(1)) * UNIT[m.group(2).lower()])


def fmt(pf):
    if pf >= 1e6 and pf % 1e5 == 0:
        return f"{pf/1e6:g}uF"
    if pf >= 1e3:
        return f"{pf/1e3:g}nF"
    return f"{pf:g}pF"


def extract(path, rail_re, mode, ignore):
    rails, caps = [], []   # (name, x, y) / (pf, x, y)
    with pdfplumber.open(path) as pdf:
        for pi, page in enumerate(pdf.pages):
            yoff = pi * 10000
            for w in page.extract_words(keep_blank_chars=False):
                t = w["text"].strip("(),;:")
                x, y = (w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2 + yoff
                if rail_re.fullmatch(t.upper()):
                    rails.append((norm_rail(t), x, y))
                else:
                    v = cap_pf(t)
                    if v is not None and v not in ignore:
                        caps.append((v, x, y))
    names = Counter(n for n, _, _ in rails)
    if mode == "auto":
        mode = "section" if names and min(names.values()) >= 2 else "shared"
    result = {n: Counter() for n in names}
    if mode == "shared":
        bank = Counter(v for v, _, _ in caps)
        for n in result:
            result[n] = bank.copy()
    else:
        for v, x, y in caps:
            n = min(rails, key=lambda r: math.hypot((r[1] - x) * 0.3, r[2] - y))[0]
            result[n][v] += 1
    return mode, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--rail-regex", default=DEF_RAIL)
    ap.add_argument("--ignore", nargs="*", default=[], help="비교에서 뺄 캡 값 (예: 100nF)")
    ap.add_argument("--mode-a", default="auto", choices=["auto", "section", "shared"])
    ap.add_argument("--mode-b", default="auto", choices=["auto", "section", "shared"])
    a = ap.parse_args()
    rail_re = re.compile(a.rail_regex)
    ign = set()
    for s in a.ignore:
        m = CAP_RE.match(s)
        ign.add(round(float(m.group(1)) * UNIT[m.group(2).lower()]))
    ma, ra = extract(a.a, rail_re, a.mode_a, ign)
    mb, rb = extract(a.b, rail_re, a.mode_b, ign)
    print(f"A: {a.a} [{ma}]  rails={len(ra)}\nB: {a.b} [{mb}]  rails={len(rb)}\n")
    ok = True
    for n in sorted(set(ra) | set(rb)):
        if n not in ra or n not in rb:
            print(f"[FAIL] {n}: {'A' if n not in ra else 'B'} 에 없음"); ok = False; continue
        ca, cb = ra[n], rb[n]
        if ca == cb:
            print(f"[ OK ] {n}: {', '.join(fmt(v)+('x%d'%c if c>1 else '') for v,c in sorted(ca.items()))}")
        else:
            ok = False
            print(f"[FAIL] {n}")
            for v in sorted(set(ca) | set(cb)):
                if ca[v] != cb[v]:
                    print(f"         {fmt(v)}: A={ca[v]}  B={cb[v]}")
    print("\n결과:", "동일" if ok else "불일치")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
