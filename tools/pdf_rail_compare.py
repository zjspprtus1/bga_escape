#!/usr/bin/env python3
"""두 입력(PDF 또는 캡처 이미지)의 전원 레일 / 디커플링 캡 구성이 같은지 비교.

사용:
  python3 pdf_rail_compare.py 작업.pdf 원본_캡처.png --ignore 100nF
  python3 pdf_rail_compare.py a.pdf b.pdf --vision        # PDF도 비전으로 읽기

입력 종류별 추출 방식
  .pdf            : 텍스트 레이어 직접 파싱 (API 불필요, 벡터 텍스트 PDF만)
  .png/.jpg/...   : Claude 비전 API로 읽기 (ANTHROPIC_API_KEY 필요, pip install anthropic pillow)
  --vision        : PDF도 페이지를 이미지로 렌더링해서 비전으로 읽기

추출 항목
  - 레일 이름   : VDD 가 들어간 net 이름. ADC_/KDC_ 접두사, _CAP, _0 접미사는 정규화
  - 캡 값       : 4.7uF, 10UF, 100nF ... -> pF 단위 정수로 정규화
모드
  section : 레일마다 구간이 따로 있음(회로도). 캡을 가장 가까운 레일 이름에 할당
  shared  : 레일 목록 박스 하나 + 캡 뱅크 하나(블록도). 모든 캡이 모든 레일에 공통
  auto    : 레일 이름이 2번 이상 등장하면 section, 아니면 shared
"""
import argparse, base64, io, json, os, re, sys, math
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


IMG_EXT = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
           ".gif": "image/gif", ".webp": "image/webp"}
DEFAULT_MODEL = "claude-opus-5-5"
ASSUME_YES = False

VISION_SCHEMA = {
    "type": "object",
    "properties": {
        "rails": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "caps": {"type": "array", "items": {
                        "type": "object",
                        "properties": {"value": {"type": "string"}, "ref": {"type": "string"}},
                        "required": ["value", "ref"], "additionalProperties": False}},
                },
                "required": ["name", "caps"], "additionalProperties": False,
            },
        },
        "uncertain": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["rails", "uncertain"], "additionalProperties": False,
}

VISION_PROMPT = """이미지는 전원 레일(power rail)과 디커플링 캐패시터를 보여주는 회로도 또는 블록 다이어그램이다.
각 전원 레일마다 그 레일에 붙은 캐패시터를 모두 추출해서 JSON으로 답해라.

규칙:
- name: 레일 이름 (예: VDD_NPU_M, AVDD085_PCIE_4L). 큰 제목 글씨나 net 이름에서 읽어라.
- caps[].value: 이미지에 적힌 값을 글자 그대로 (예: "4.7UF", "10uF", "100nF"). 소수점을 절대 빠뜨리거나 추가하지 마라 (4.7uF 와 47uF 는 다르다).
- caps[].ref: 레퍼런스 번호 (C0117 등). 안 보이면 "".
- 블록 다이어그램처럼 여러 레일이 캐패시터 뱅크 하나를 공유하면, 같은 캐패시터 목록을 각 레일에 똑같이 넣어라.
- 캐패시터 수를 세어서 그림에 보이는 개수만큼 정확히 넣어라 (같은 값이 2개면 2번).
- 확신이 없는 값은 가장 그럴듯한 값을 넣고, uncertain 배열에 "레일명: 이유" 로 적어라.
- 게이트 RC 필터용 캡, 저항 등 전원 디커플링이 아닌 것도 보이면 일단 포함하되 ref 로 구분할 수 있게 해라."""


def _png_bytes(img, min_edge=1600):
    from PIL import Image
    img = img.convert("RGB")
    if max(img.size) < min_edge:                       # 작은 캡처는 확대해서 글자 인식률 향상
        k = math.ceil(min_edge / max(img.size))
        img = img.resize((img.width * k, img.height * k), Image.LANCZOS)
    buf = io.BytesIO(); img.save(buf, "PNG")
    return buf.getvalue()


def load_images(path, force_vision):
    """(png bytes) 리스트. 이미지 파일이면 1장, PDF 면 페이지별 렌더링."""
    from PIL import Image
    if os.path.splitext(path)[1].lower() in IMG_EXT:
        return [_png_bytes(Image.open(path))]
    with pdfplumber.open(path) as pdf:
        return [_png_bytes(pg.to_image(resolution=200).original) for pg in pdf.pages]


def vision_extract(path, model, dump=False):
    try:
        import anthropic
    except ImportError:
        sys.exit("anthropic 패키지가 필요합니다: pip install anthropic pillow")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY 환경변수를 설정하세요 (또는 `ant auth login`).")
    print(f"[주의] '{path}' 이미지가 Anthropic API 서버로 전송됩니다. "
          "사내 보안 규정을 확인하세요.", file=sys.stderr)
    if not ASSUME_YES:
        try:
            ok = input("전송할까요? [y/N] ").strip().lower() == "y"
        except EOFError:
            ok = False
        if not ok:
            sys.exit("취소됨 (아무것도 전송하지 않았습니다). 비대화형이면 -y 를 쓰세요.")
    client = anthropic.Anthropic()
    content = []
    for png in load_images(path, True):
        content.append({"type": "image", "source": {
            "type": "base64", "media_type": "image/png",
            "data": base64.standard_b64encode(png).decode()}})
    content.append({"type": "text", "text": VISION_PROMPT})
    try:
        resp = client.messages.create(
            model=model, max_tokens=16000,
            output_config={"effort": "high",
                           "format": {"type": "json_schema", "schema": VISION_SCHEMA}},
            messages=[{"role": "user", "content": content}],
        )
    except anthropic.APIStatusError as e:
        sys.exit(f"API 오류 {e.status_code}: {e.message}")
    except anthropic.APIConnectionError as e:
        sys.exit(f"네트워크 오류: {e}")
    if resp.stop_reason == "refusal":
        sys.exit("모델이 응답을 거부했습니다: %s" % (resp.stop_details,))
    if resp.stop_reason == "max_tokens":
        sys.exit("응답이 잘렸습니다 (max_tokens)")
    data = json.loads(next(b.text for b in resp.content if b.type == "text"))
    if dump:
        print(f"--- vision 추출 결과: {path}\n{json.dumps(data, ensure_ascii=False, indent=1)}\n", file=sys.stderr)
    return data


def from_vision(data, ignore):
    result = {}
    for r in data["rails"]:
        n = norm_rail(r["name"])
        c = result.setdefault(n, Counter())
        for cap in r["caps"]:
            v = cap_pf(cap["value"].replace(" ", ""))
            if v is None:
                print(f"[warn] {n}: 캡 값을 해석 못 함: {cap['value']!r}", file=sys.stderr)
            elif v not in ignore:
                c[v] += 1
    for u in data["uncertain"]:
        print(f"[확인 필요] {u}", file=sys.stderr)
    return result


def load(path, rail_re, mode, ignore, vision, model, dump):
    is_img = os.path.splitext(path)[1].lower() in IMG_EXT
    if is_img or vision:
        return "vision", from_vision(vision_extract(path, model, dump), ignore)
    return extract(path, rail_re, mode, ignore)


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
    ap.add_argument("--vision", action="store_true", help="PDF도 Claude 비전으로 읽기")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dump", action="store_true", help="비전이 읽은 원본 JSON을 stderr에 출력 (검증용)")
    ap.add_argument("-y", "--yes", action="store_true", help="외부 전송 확인 질문 생략")
    a = ap.parse_args()
    global ASSUME_YES
    ASSUME_YES = a.yes
    rail_re = re.compile(a.rail_regex)
    ign = set()
    for s in a.ignore:
        m = CAP_RE.match(s)
        ign.add(round(float(m.group(1)) * UNIT[m.group(2).lower()]))
    ma, ra = load(a.a, rail_re, a.mode_a, ign, a.vision, a.model, a.dump)
    mb, rb = load(a.b, rail_re, a.mode_b, ign, a.vision, a.model, a.dump)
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
