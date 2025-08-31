# -*- coding: utf-8 -*-
"""
PDF 성경 구절 추출 + 정규식 태깅 + 1000개 백필 샘플링 (최종본)
-------------------------------------------------------------
입력:  ./pdfs/*.pdf   (예: 1-01창세기.pdf, 1-02출애굽기.pdf ...)
출력:  bible_all.csv               (book,chapter,verse,text)
      bible_tagged_1000.csv       (book,chapter,verse,text,tags)
필요:  pip install pdfminer.six pandas
실행:  python pdf_to_tagged_csv.py
"""

import re
import sys
import random
from pathlib import Path
import pandas as pd
from pdfminer.high_level import extract_text

random.seed(42)

# ========================= 경로 =========================
def get_pdf_dir() -> Path:
    here = Path(__file__).parent.resolve()
    pdf_path = here / "pdfs"
    if not pdf_path.exists():
        print(f"[오류] pdfs 폴더가 없습니다. 여기에 PDF를 넣어주세요:\n  {pdf_path}")
        sys.exit(1)
    return pdf_path

PDF_DIR   = get_pdf_dir()
ALL_OUT   = Path("bible_all.csv")
TAGGED_OUT= Path("bible_tagged_1000.csv")

# ========================= 책 약어 매핑 =========================
BOOK_MAP = {
    "창": "창세기", "창세기": "창세기",
    "출": "출애굽기", "출애굽기": "출애굽기",
    "레": "레위기", "레위기": "레위기",
    "민": "민수기", "민수기": "민수기",
    "신": "신명기", "신명기": "신명기",
    "수": "여호수아", "여호수아": "여호수아",
    "삿": "사사기", "사사기": "사사기",
    "룻": "룻기",   "룻기": "룻기",
    "삼상": "사무엘상", "사무엘상": "사무엘상",
    "삼하": "사무엘하", "사무엘하": "사무엘하",
    # 필요 시 계속 추가(열왕기상/하, 역대상/하, 시편, 잠언, …)
}

# 예: "창1:1", "룻 1:16", "삼상2:1"
VERSE_HEAD = re.compile(r"^\s*([가-힣]{1,3}|[가-힣]{2,3}상|[가-힣]{2,3}하)\s?(\d+):(\d+)\s")

def guess_book_from_line(token: str) -> str:
    return BOOK_MAP.get(token.replace(" ", ""), token.replace(" ", ""))

def guess_book_from_filename(name: str) -> str:
    base = Path(name).stem
    m = re.search(r"(창세기|출애굽기|레위기|민수기|신명기|여호수아|사사기|룻기|사무엘상|사무엘하|창|출|레|민|신|수|삿|룻|삼상|삼하)", base)
    return BOOK_MAP.get(m.group(1), m.group(1)) if m else ""

# ========================= PDF 파서 =========================
def parse_pdf(pdf_path: Path):
    txt = extract_text(str(pdf_path))
    lines = [re.sub(r"\s+", " ", l).strip() for l in txt.splitlines()]
    rows = []
    cur = None
    default_book = guess_book_from_filename(pdf_path.name)

    for line in lines:
        m = VERSE_HEAD.match(line)
        if m:
            book_raw, chap, verse = m.group(1), int(m.group(2)), int(m.group(3))
            book = guess_book_from_line(book_raw) or default_book
            content = line[m.end():].strip()
            if cur:
                rows.append(cur)
            cur = {"book": book, "chapter": chap, "verse": verse, "text": content}
        else:
            if cur and line:
                cur["text"] += " " + line
    if cur:
        rows.append(cur)
    return rows

def load_all_pdfs(pdf_dir: Path) -> pd.DataFrame:
    all_rows = []
    for p in sorted(pdf_dir.glob("*.pdf")):
        try:
            all_rows.extend(parse_pdf(p))
        except Exception as e:
            print(f"[경고] {p.name} 처리 실패: {e}")
    return pd.DataFrame(all_rows, columns=["book", "chapter", "verse", "text"])

# ========================= 정규식 태깅 =========================
TAG_REGEX = {
    "위로": [r"위로", r"안위", r"위로하", r"쉬게 하", r"안식(?:을|으로)? 주", r"피난처", r"요새", r"붙들(?:리|어)", r"함께 하[시셨]다", r"임마누엘"],
    "평안": [r"평안", r"평강", r"안식", r"쉼", r"고요", r"안정", r"마음[이가] (?:편안|평안)"],
    "두려움": [r"두려(움|워|우)[^ ]*", r"무서[운워]", r"겁", r"놀라지 말", r"두려워하지 말"],
    "용기": [r"담대하", r"강하고 담대하", r"굳세", r"힘(?:을|이) 주", r"용기"],
    "불안": [r"불안", r"염려", r"걱정", r"근심", r"초조"],
    "감사": [r"감사(?:하라|합니다|하며|하였|드리)", r"감사함", r"감사드리", r"은혜에 감사"],
    "기쁨": [r"기쁨", r"기뻐(?:하라|하며|하였)", r"즐거[움워]?", r"환희", r"기쁘"],
    "찬양": [r"찬양(?:하라|하며|하였)", r"찬송(?:하라|하며|하였)", r"송축(?:하라|하며)", r"할렐루야"],
    "소망": [r"소망", r"희망", r"바라(?:며|노라|리라)", r"기다리"],
    "사랑": [r"사랑(?:하라|하며|하였|의|은)", r"인애", r"자비", r"긍휼"],
    "용서": [r"용서(?:하라|하며|하였)", r"사하(?:라|시다|심)", r"죄를 사", r"죄 사함"],
    "회개": [r"회개(?:하라|하며|하였)", r"돌이키(?:라|며)", r"자복", r"통회", r"뉘우"],
    "인내": [r"인내", r"견디(?:라|며)", r"참으(?:라|며)", r"긴[ ]?참음"],
    "지혜": [r"지혜", r"명철", r"총명", r"분별", r"슬기"],
    "겸손": [r"겸손", r"낮추(?:라|시다|심)", r"겸비", r"교만[^ ]* 버리"],
    "믿음": [r"믿음", r"믿으(?:라|며|니라|니)", r"신뢰", r"의지하", r"주를 의지"],
    "순종": [r"순종(?:하라|하며|하였)", r"명령(?:을)? 지키", r"계명(?:을)? 지키", r"말씀에 순종"],
    "기도": [r"기도(?:하라|하며|하였)", r"간구", r"부르짖", r"호소", r"강청"],
    "보호": [r"지키시", r"보호", r"그늘", r"방패", r"요새", r"피난처"],
    "치유": [r"치유", r"치료", r"낫게", r"고치(?:시다|셨|리라|니라)", r"상처를 고치"],
}
# 태그 목표 개수
TARGET_N = 1000
# 균형 샘플 상한 (원하면 조절)
PER_TAG_LIMIT = {
    "위로": 80, "평안": 70, "두려움": 60, "용기": 60, "불안": 60,
    "감사": 60, "기쁨": 60, "찬양": 60, "소망": 50, "사랑": 90,
    "용서": 40, "회개": 40, "인내": 50, "지혜": 70, "겸손": 40,
    "믿음": 80, "순종": 40, "기도": 60, "보호": 50, "치유": 40,
}

def tag_text(text: str):
    t = text or ""
    tags = []
    for tag, pats in TAG_REGEX.items():
        if any(re.search(p, t, flags=re.IGNORECASE) for p in pats):
            tags.append(tag)
    return sorted(set(tags))

# ========================= 메인 =========================
def main():
    df = load_all_pdfs(PDF_DIR)
    # 정리
    df["text"] = df["text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["text"].str.len() > 0]

    df.to_csv(ALL_OUT, index=False, encoding="utf-8-sig")
    print(f"[완료] 전체 구절 저장: {ALL_OUT} (rows={len(df)})")

    # 태깅
    df["tags_list"] = df["text"].apply(tag_text)
    tagged = df[df["tags_list"].map(len) > 0].copy()

    # 태그별 균형 샘플링
    picked_idx = set()
    out_rows = []
    for tag, limit in PER_TAG_LIMIT.items():
        cand = tagged[tagged["tags_list"].map(lambda ts: tag in ts)].sample(frac=1.0, random_state=42)
        taken = 0
        for i, r in cand.iterrows():
            if i in picked_idx:
                continue
            out_rows.append({
                "book": r["book"],
                "chapter": int(r["chapter"]),
                "verse": int(r["verse"]),
                "text": r["text"],
                "tags": ",".join(r["tags_list"]),
            })
            picked_idx.add(i)
            taken += 1
            if taken >= limit:
                break

    # 부족하면 태그된 나머지 절로 백필하여 항상 TARGET_N까지
    if len(out_rows) < TARGET_N:
        remaining = tagged[~tagged.index.isin(picked_idx)]
        need = TARGET_N - len(out_rows)
        if need > 0 and len(remaining) > 0:
            extra = remaining.sample(n=min(need, len(remaining)), random_state=123)
            for _, r in extra.iterrows():
                out_rows.append({
                    "book": r["book"],
                    "chapter": int(r["chapter"]),
                    "verse": int(r["verse"]),
                    "text": r["text"],
                    "tags": ",".join(r["tags_list"]),
                })

    # 넘치면 1000개로 컷
    if len(out_rows) > TARGET_N:
        random.shuffle(out_rows)
        out_rows = out_rows[:TARGET_N]

    out = pd.DataFrame(out_rows, columns=["book", "chapter", "verse", "text", "tags"])
    out.to_csv(TAGGED_OUT, index=False, encoding="utf-8-sig")
    print(f"[완료] 태그 구절 {TARGET_N}개 저장: {TAGGED_OUT} (rows={len(out)})")

if __name__ == "__main__":
    main()
