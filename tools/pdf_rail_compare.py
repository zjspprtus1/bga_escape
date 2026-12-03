#!/usr/bin/env python3
"""두 입력(PDF 또는 캡처 이미지)의 전원 레일 / 디커플링 캡 구성이 같은지 비교. 전부 로컬 실행.

사용:
  python3 pdf_rail_compare.py 작업.pdf 원본_캡처.png --ignore 100nF

입력별 추출 방식 (외부 전송 없음)
  .pdf          : 텍스트 레이어 직접 파싱           (pip install pdfplumber)
  .png/.jpg ... : 로컬 OCR(rapidocr, 오프라인)       (pip install rapidocr-onnxruntime pillow)

추출 항목
  - 레일 이름   : VDD 가 들어간 net 이름. ADC_/KDC_ 접두사, _CAP, _0 접미사는 정규화
  - 캡 값       : 4.7uF, 10UF, 100nF ... -> pF 단위 정수로 정규화
모드
  section : 레일마다 구간이 따로 있음(회로도). 캡을 가장 가까운 레일 이름에 할당
  shared  : 레일 목록 박스 하나 + 캡 뱅크 하나(블록도). 모든 캡이 모든 레일에 공통
  auto    : 레일 이름이 2번 이상 등장하면 section, 아니면 shared
"""
import argparse, os, re, sys, math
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


def rail_key(tok):
    """매칭용 키: OCR이 _ 를 빠뜨리거나 0 을 O 로 읽어도 같은 키가 되게 한다."""
    k = re.sub(r"[^A-Z0-9]", "", tok.upper())
    k = re.sub(r"^(ADC|KDC)", "", k)
    k = re.sub(r"[0O]$", "", k)
    k = re.sub(r"CAP$", "", k)
    return re.sub(r"[0O]$", "", k)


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


IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
_OCR = None
LOW_CONF = 0.85
_DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "i": "1", ",": ".", "S": "5"})
_CAPFIX = re.compile(r"^([0-9OolIi.,S]+)([pnuµμPNU]F)$")


def fix_cap_token(t):
    """OCR 오인식 보정: 1OUF -> 10UF, 4,7UF -> 4.7UF"""
    m = _CAPFIX.match(t)
    return m.group(1).translate(_DIGIT_FIX) + m.group(2) if m else t


def words_from_pdf(path):
    """[(text, x, y, conf)] - PDF 텍스트 레이어"""
    out = []
    with pdfplumber.open(path) as pdf:
        for pi, page in enumerate(pdf.pages):
            for w in page.extract_words(keep_blank_chars=False):
                out.append((w["text"], (w["x0"] + w["x1"]) / 2,
                            (w["top"] + w["bottom"]) / 2 + pi * 10000, 1.0))
    return out


def words_from_image(path, rail_re, scale_to=2400):
    """[(text, x, y, conf)] - 로컬 OCR (rapidocr-onnxruntime, 오프라인)"""
    try:
        import numpy as np
        from PIL import Image
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        sys.exit("pip install rapidocr-onnxruntime pillow numpy")
    global _OCR
    _OCR = _OCR or RapidOCR()
    img = Image.open(path).convert("RGB")
    k = max(1.0, scale_to / max(img.size))          # 작은 캡처는 확대
    if k > 1:
        img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
    res, _ = _OCR(np.array(img))
    lines = []   # [text, x0, x1, y, h, score]
    for box, text, score in res or []:
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        lines.append([text, min(xs) / k, max(xs) / k, sum(ys) / len(ys) / k,
                      (max(ys) - min(ys)) / k, float(score)])
    # 큰 제목 글씨의 _ 때문에 OCR이 "VDD" "NPU" "M" 으로 쪼갠 레일 이름을 다시 이어붙임
    lines.sort(key=lambda l: (round(l[3] / max(l[4], 1)), l[1]))
    merged_lines = []
    for l in lines:
        pv = merged_lines[-1] if merged_lines else None
        if (pv and abs(l[3] - pv[3]) < 0.5 * pv[4] and 0 <= l[1] - pv[2] <= 2.5 * pv[4]
                and rail_re.fullmatch((pv[0] + "_" + l[0]).replace(" ", "_").upper())):
            pv[0] += "_" + l[0]; pv[2] = l[2]; pv[5] = min(pv[5], l[5])
        else:
            merged_lines.append(l)
    out = []
    for text, x0, x1, y, h, score in merged_lines:
        toks = [text.replace(" ", "_")] if rail_re.fullmatch(text.replace(" ", "_").upper()) else text.split()
        # "4.7 UF" 처럼 쪼개진 값 합치기
        merged = []
        for t in toks:
            if merged and re.fullmatch(r"[pnuµμPNU]F", t, re.I) and re.fullmatch(r"[0-9OolIi.,S]+", merged[-1]):
                merged[-1] += t
            else:
                merged.append(t)
        n = max(sum(len(t) for t in merged), 1); pos = 0
        for t in merged:                              # 줄 안에서 단어 x 위치 추정
            out.append((t, x0 + (x1 - x0) * (pos + len(t) / 2) / n, y, float(score)))
            pos += len(t)
    return out


def extract(path, rail_re, mode, ignore):
    is_img = os.path.splitext(path)[1].lower() in IMG_EXT
    words = words_from_image(path, rail_re) if is_img else words_from_pdf(path)
    rails, caps, disp = [], [], {}   # (key, x, y) / (pf, x, y) / key->표시 이름
    for text, x, y, conf in words:
        t = text.strip("(),;:")
        if is_img:
            t = fix_cap_token(t)
            t = re.sub(r"_O$", "_0", t)
        if rail_re.fullmatch(t.upper()):
            rails.append((rail_key(t), x, y))
            nm = norm_rail(t)
            if nm.count("_") > disp.get(rail_key(t), "").count("_") or rail_key(t) not in disp:
                disp[rail_key(t)] = nm
        else:
            parts = re.findall(r"\d+(?:\.\d+)?[pnuµμ]F", t, re.I) if is_img and len(t) > 6 else [t]
            if len(parts) > 1:                       # "47UF47UF" 처럼 붙은 경우
                for q in parts:
                    v = cap_pf(q)
                    if v is not None and v not in ignore:
                        caps.append((v, x, y))
                print(f"[확인 필요] {os.path.basename(path)}: '{text}' 붙어서 읽힘 -> {parts}", file=sys.stderr)
                continue
            v = cap_pf(t)
            if v is None and is_img and re.search(r"\d.*[0-9OUuNnPp]F?$", t) and re.search(r"F$|0F$", t, re.I):
                print(f"[확인 필요] {os.path.basename(path)}: '{text}' 캡 값으로 해석 못 함 "
                      f"(x={x:.0f}, y={y:.0f})", file=sys.stderr)
            if v is not None and v not in ignore:
                caps.append((v, x, y))
                if conf < LOW_CONF:
                    print(f"[확인 필요] {os.path.basename(path)}: '{text}' OCR 신뢰도 {conf:.2f} "
                          f"(x={x:.0f}, y={y:.0f})", file=sys.stderr)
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
    return ("ocr+" if is_img else "") + mode, result, disp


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
    ma, ra, da = extract(a.a, rail_re, a.mode_a, ign)
    mb, rb, db = extract(a.b, rail_re, a.mode_b, ign)
    print(f"A: {a.a} [{ma}]  rails={len(ra)}\nB: {a.b} [{mb}]  rails={len(rb)}\n")
    ok = True
    disp = {**db, **da}
    for n in sorted(set(ra) | set(rb), key=lambda k: disp[k]):
        name = disp[n]
        if n not in ra or n not in rb:
            print(f"[FAIL] {name}: {'A' if n not in ra else 'B'} 에 없음"); ok = False; continue
        ca, cb = ra[n], rb[n]
        if ca == cb:
            print(f"[ OK ] {name}: {', '.join(fmt(v)+('x%d'%c if c>1 else '') for v,c in sorted(ca.items()))}")
        else:
            ok = False
            print(f"[FAIL] {name}")
            for v in sorted(set(ca) | set(cb)):
                if ca[v] != cb[v]:
                    print(f"         {fmt(v)}: A={ca[v]}  B={cb[v]}")
    print("\n결과:", "동일" if ok else "불일치")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
