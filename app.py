# -*- coding: utf-8 -*-
"""
성경 구절 찾기 AI — Flask UI
- TF-IDF + 코사인 유사도
- 상황문장 → 태그 매핑(intent2tags) + 키워드 보너스
- 하이라이트/추천 키워드/태그칩/다크모드/복사 버튼
필요 패키지: flask, pandas, numpy, scikit-learn
"""

import re
import html
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class BibleSearchEngine:
    def __init__(self, csv_file: str):
        # Windows CSV 안전 인코딩
        self.df = pd.read_csv(csv_file, encoding="utf-8-sig")

        # 본문 + 태그를 합쳐서 인덱싱(태그는 약한 가중치 효과)
        corpus = (self.df["text"].fillna("") + " " + self.df.get("tags", "").fillna("")).tolist()

        # 한국어에서 토크나이저 없이도 무난한 문자 n-gram
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self.matrix = self.vectorizer.fit_transform(corpus)

        # 쿼리 확장 사전(동의어/연관어)
        self.expansion = {
            "위로": ["위로", "평안", "안위", "힘", "격려", "쉬게"],
            "두려움": ["두려움", "무서움", "놀라움", "겁", "공포"],
            "불안": ["불안", "염려", "걱정", "근심"],
            "용기": ["용기", "담대", "강하고", "굳세게"],
            "평안": ["평안", "평강", "안식", "쉼"],
            "쉼": ["쉼", "쉬게", "휴식", "안식"],
            "기쁨": ["기쁨", "기뻐", "즐거움", "즐거워", "환희"],
            "감사": ["감사", "감사하라", "감사함", "감사합니다"],
            "찬양": ["찬양", "찬송", "송축", "할렐루야"],
        }

        # 상황문장 → 태그 매핑(간단 규칙)
        self.intent2tags = {
            "집에 가고싶": ["위로", "평안", "쉼"],
            "외롭": ["위로", "평안"],
            "너무 힘들": ["위로", "평안"],
            "힘들어": ["위로", "평안"],
            "불안": ["불안", "평안", "위로"],
            "걱정": ["불안", "평안", "위로"],
            "근심": ["불안", "평안", "위로"],
            "두려": ["두려움", "용기", "위로"],
            "무섭": ["두려움", "용기", "위로"],
            "자신 없어": ["용기", "담대"],
            "할 수 있을까": ["용기", "담대"],
            "위로": ["위로", "평안"],
            "평안": ["평안", "위로"],
            "쉼": ["쉼", "평안", "위로"],
            # 긍정/축하
            "기뻐": ["기쁨", "감사", "찬양"],
            "행복": ["기쁨", "감사", "찬양"],
            "축하": ["기쁨", "감사", "찬양"],
            "축복": ["기쁨", "감사", "찬양"],
            "합격": ["기쁨", "감사", "찬양"],
            "잘봤": ["기쁨", "감사", "찬양"],  # 시험 잘봤어
        }

        # 본문에 있으면 가점 주는 핵심 키워드(간단)
        self.core_keywords = [
            "위로","평안","두려워하지 말라","두려움","불안","걱정","용기","담대","쉼","평강","쉬게 하리라","함께",
            "기쁨","기뻐","즐거워","감사","찬양","찬송","송축","할렐루야"
        ]

    def _expand_query(self, q: str) -> str:
        toks = re.findall(r"[가-힣A-Za-z0-9]+", q)
        expanded = toks[:]
        for t in toks:
            if t in self.expansion:
                expanded.extend(self.expansion[t])
        return " ".join(expanded)

    def search(self, query: str, top_k: int = 5):
        # (0) 상황문장 태그 추출
        intent_tags = []
        for key, tags in self.intent2tags.items():
            if key in query:
                intent_tags.extend(tags)
        intent_tags = list(set(intent_tags))

        # (1) TF-IDF 기본 점수
        q = self._expand_query(query)
        q_vec = self.vectorizer.transform([q])
        sims = cosine_similarity(q_vec, self.matrix).ravel()

        # (2) 보너스: 태그 겹침 + 핵심키워드 히트
        bonus = np.zeros(len(self.df), dtype=float)
        for i in range(len(self.df)):
            row = self.df.iloc[i]
            row_tags = [t.strip() for t in str(row.get("tags", "")).split(",") if t.strip()]
            text = str(row["text"])

            tag_overlap = 0.0
            if intent_tags and row_tags:
                overlap = len(set(intent_tags) & set(row_tags))
                tag_overlap = min(1.0, overlap / 2.0)  # 0.5~1.0 정도 가점

            kw_hits = sum(1 for kw in self.core_keywords if (kw in query) and (kw in text))
            keyword_bonus = min(1.0, kw_hits * 0.5)

            bonus[i] = 0.25 * tag_overlap + 0.15 * keyword_bonus

        # (3) 최종 점수
        final = 0.6 * sims + 0.4 * bonus

        # (4) 상위 k 선정
        top_idx = final.argsort()[::-1][:top_k]
        results = []
        for i in top_idx:
            row = self.df.iloc[i]
            results.append({
                "score": float(final[i]),
                "ref": f"{row['book']} {int(row['chapter'])}:{int(row['verse'])}",
                "text": row["text"],
                "tags": row.get("tags", "")
            })
        return results

    def highlight(self, text: str, query: str) -> str:
        """쿼리 토큰을 본문에 하이라이트(간단)"""
        q_tokens = sorted(set(re.findall(r"[가-힣A-Za-z0-9]+", query)), key=len, reverse=True)
        safe = html.escape(text)
        for tok in q_tokens:
            if len(tok) < 2:
                continue
            # HTML 이스케이프된 상태 기준으로 치환
            safe = re.sub(re.escape(html.escape(tok)), lambda m: f"<mark>{m.group(0)}</mark>", safe, flags=re.IGNORECASE)
        return safe


def create_app():
    app = Flask(__name__, static_folder="static", template_folder="templates")

    # CSV 자동 탐색(프로젝트 루트에서)
    csv = Path("bible_tagged_300.csv")
    if not csv.exists():
        csv = Path("sample_kor_bible.csv")
    if not csv.exists():
        raise FileNotFoundError("CSV를 찾을 수 없습니다. sample_kor_bible.csv 또는 bible_tagged_300.csv를 프로젝트 루트에 두세요.")

    engine = BibleSearchEngine(str(csv))

    SUGGESTS = ["위로", "불안", "두려움", "용기", "평안", "쉼", "항상 기뻐", "감사", "찬양"]

    @app.route("/", methods=["GET", "POST"])
    def index():
        query = ""
        results = []
        if request.method == "POST":
            query = request.form.get("query", "").strip()
            if query:
                results = engine.search(query, top_k=100)
                for r in results:
                    r["text_highlight"] = engine.highlight(r["text"], query)
        return render_template("index.html", query=query, results=results, suggests=SUGGESTS)

    @app.route("/health")
    def health():
        return {"status": "ok"}

    return app


if __name__ == "__main__":
    app = create_app()
    # Windows 경로에 공백 있어도 ok
    app.run(host="0.0.0.0", port=5000, debug=False)


