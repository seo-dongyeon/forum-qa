"""RAG 테스트용 공통 준비물.

진짜 Gemini를 부르지 않는다(키·네트워크·요금·한도 없이, 매번 같은 결과가 나오게).
대신 llm.embed / llm.generate 자리에 가짜 함수를 끼워 넣는다(monkeypatch).

가짜 임베딩 원리
  KEYWORDS의 단어마다 벡터의 한 칸을 맡긴다. 텍스트에 그 단어가 몇 번 나오는지 세서 벡터를 만든다.
    "fork 후 printf" → fork 칸 1, printf 칸 1, 나머지 0
  진짜 임베딩처럼 "의미"는 모르지만, 같은 단어를 공유하면 방향이 비슷해진다는 성질은 같아서
  검색 흐름을 확인하기엔 충분하다. 키워드가 하나도 없으면 영벡터 → 어떤 글과도 유사도 0.
"""
import pytest

import rag
from app import create_app

KEYWORDS = ["fork", "printf", "버퍼", "alarm", "priority", "malloc", "realloc",
            "페이지", "폴트", "lazy", "포인터", "그래프", "proxy", "세마포어"]


def fake_vector(text):
    text = text.lower()
    return [float(text.count(word)) for word in KEYWORDS]


class FakeLLM:
    """가짜 llm 모듈.

    generate는 두 용도로 불린다.
      1) 검색어 재작성(rag.rewrite_query): system이 rag.REWRITE_SYSTEM이다.
         → rewrite_calls에 기록하고 self.rewrite를 돌려준다.
           self.rewrite가 None이면 질문을 그대로 돌려준다("재작성해도 바뀐 게 없음"과 같아서
           rag는 원래 질문만으로 검색한다). 그래서 재작성을 신경 쓰지 않는 기존 테스트는 예전과 똑같이 돈다.
      2) 답변 생성(rag.ask): 그 밖의 경우. generate_calls에 기록하고 self.answer를 돌려준다.
    둘을 나눠 기록하는 이유: "근거 없으면 생성 모델을 안 부른다" 같은 테스트는 답변 생성만 세야 해서.
    """

    def __init__(self):
        self.embed_calls = []     # embed가 받은 텍스트 리스트들
        self.generate_calls = []  # 답변 생성용 generate가 받은 (prompt, system)
        self.rewrite_calls = []   # 재작성용 generate가 받은 prompt
        self.answer = "stdout 버퍼 때문이야 [#9]"
        self.rewrite = None       # 재작성 결과로 돌려줄 문자열. None이면 질문 그대로

    def embed(self, texts, task_type="RETRIEVAL_DOCUMENT"):
        if isinstance(texts, str):
            texts = [texts]
        self.embed_calls.append(list(texts))
        return [fake_vector(t) for t in texts]

    def generate(self, prompt, system=None, temperature=0.3):
        if system == rag.REWRITE_SYSTEM:
            self.rewrite_calls.append(prompt)
            if self.rewrite is None:
                return prompt.removeprefix("질문: ")  # rewrite_query가 "질문: ..." 모양으로 보낸다
            return self.rewrite
        self.generate_calls.append((prompt, system))
        return self.answer


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLLM()
    # rag.py는 `import llm` 후 llm.embed(...)로 부르므로 rag.llm 모듈의 속성을 바꾸면 된다.
    monkeypatch.setattr(rag.llm, "embed", fake.embed)
    monkeypatch.setattr(rag.llm, "generate", fake.generate)
    return fake


@pytest.fixture
def app(tmp_path):
    return create_app(database=str(tmp_path / "test.db"))
