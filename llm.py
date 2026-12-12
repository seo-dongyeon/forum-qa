"""Gemini 호출 모듈 (Day 2).

다른 코드(RAG·MCP·Agent)는 Gemini SDK를 직접 만지지 않고 이 파일의 두 함수만 쓴다.
- generate(prompt, system=None)  -> str           : 텍스트 생성
- embed(texts, task_type=...)    -> list[list[float]] : 임베딩 벡터

실패는 전부 LLMError 하나로 바꿔서 올린다. 부르는 쪽은 except LLMError 하나만 잡고
e.kind("no_key", "rate_limit", "timeout", "api", "empty")로 경우를 나누면 된다.

설정은 리포 루트의 .env에서 읽는다.
    GEMINI_API_KEY=...            (필수)
    GEMINI_MODEL=...              (선택, 생성 모델 바꿀 때)
    GEMINI_EMBED_MODEL=...        (선택)

직접 실행하면 간단한 호출 확인을 한다:  python llm.py
"""
import math
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

BASE_DIR = Path(__file__).resolve().parent

# app.py를 어느 폴더에서 실행하든 리포 루트의 .env를 읽도록 경로를 명시한다.
# 이미 환경변수로 키가 잡혀 있으면 그쪽을 우선한다(override=False가 기본값).
load_dotenv(BASE_DIR / ".env")

# 모델 ID. 바뀌기 쉬운 값이라 .env로 덮어쓸 수 있게 했다.
GEN_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")

# gemini-embedding-001의 기본 출력은 3072차원이다. 게시글 30여 개 규모에선 768이면 충분하고
# 저장·비교 비용이 1/4로 준다. 3072가 아닌 크기로 자르면 길이가 1이 아니게 되므로 직접 정규화한다.
EMBED_DIM = 768

TIMEOUT_MS = 30_000      # 요청 하나를 기다리는 최대 시간(밀리초). SDK가 ms 단위를 쓴다.
EMBED_BATCH_SIZE = 100   # 한 번의 embed 요청에 넣을 수 있는 최대 개수


class LLMError(Exception):
    """Gemini 호출 실패를 한 종류로 묶은 예외.

    kind  : 실패 종류. 부르는 쪽이 분기할 때 쓴다.
    message: 사용자에게 그대로 보여줘도 되는 한국어 설명(키 값은 절대 넣지 않는다).
    """

    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind
        self.message = message


# ---------- 네트워크 예외 모으기 ----------
# SDK는 HTTP 통신을 httpx(구버전) 또는 그 포크인 httpx2(신버전)로 한다.
# 타임아웃·연결 실패는 SDK가 감싸주지 않고 이 라이브러리 예외가 그대로 올라오므로,
# 설치된 쪽의 예외 클래스를 모아서 잡는다. 둘은 이름만 같고 서로 다른 클래스라 둘 다 필요하다.
_TIMEOUT_ERRORS = ()
_NETWORK_ERRORS = ()
for _name in ("httpx", "httpx2"):
    try:
        _mod = __import__(_name)
    except ImportError:
        continue
    _TIMEOUT_ERRORS += (_mod.TimeoutException,)
    _NETWORK_ERRORS += (_mod.HTTPError,)


# ---------- 클라이언트 ----------

_client = None


def get_client():
    """Client를 처음 필요할 때 한 번만 만든다(지연 생성).

    import 시점에 만들면 키가 없을 때 app.py 자체가 안 뜬다.
    게시판 기본 기능은 AI 없이도 돌아가야 하므로 실제 호출 때까지 미룬다.
    """
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise LLMError("no_key", ".env에 GEMINI_API_KEY가 없어.")
        _client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=TIMEOUT_MS),
        )
    return _client


def _call(fn):
    """SDK 호출을 실행하고, 나는 예외를 LLMError로 바꾼다.

    generate/embed가 같은 에러 처리를 공유하도록 한 곳에 모았다.
    자동 재시도는 하지 않는다. 무료 티어에서 429가 나면 몇 초 안에 다시 보내도 대개 또 막히고,
    Flask 요청이 그동안 멈춰 있게 되므로 실패를 바로 알리는 쪽을 택했다.
    """
    try:
        return fn()
    except errors.APIError as e:
        # 4xx/5xx 응답. e.code가 HTTP 상태 코드다.
        if e.code == 429:
            # 무료 티어의 분당/일일 요청 한도를 넘었을 때. 잠깐 뒤에 다시 하면 풀린다.
            raise LLMError("rate_limit", "Gemini 사용 한도를 넘었어. 잠시 후 다시 시도해 줘.") from e
        # 키가 틀리면 401/403이 아니라 400(API_KEY_INVALID)이 오기도 해서 메시지로도 확인한다.
        if e.code in (401, 403) or "API key" in (e.message or ""):
            raise LLMError("api", "API 키가 잘못됐거나 권한이 없어.") from e
        if e.code == 404:
            raise LLMError("api", "모델 ID를 찾을 수 없어. GEMINI_MODEL 값을 확인해 줘.") from e
        if e.code is not None and e.code >= 500:
            raise LLMError("api", "Gemini 서버 오류야. 잠시 후 다시 시도해 줘.") from e
        raise LLMError("api", f"Gemini 요청 실패 ({e.code}): {e.message}") from e
    except _TIMEOUT_ERRORS as e:
        raise LLMError("timeout", f"Gemini 응답이 {TIMEOUT_MS // 1000}초 안에 오지 않았어.") from e
    except _NETWORK_ERRORS as e:
        # 네트워크 끊김, DNS 실패 같은 연결 문제
        raise LLMError("api", "Gemini 서버에 연결하지 못했어.") from e


# ---------- 텍스트 생성 ----------

def generate(prompt, system=None, temperature=0.3):
    """프롬프트를 보내고 답변 텍스트를 돌려준다.

    system: 역할·규칙 같은 시스템 지시문. RAG에서 "근거가 없으면 모른다고 답해" 같은 규칙을 넣는다.
    temperature: 낮을수록 답이 일정하다. 게시판 도우미는 사실 위주라 낮게 둔다.
    """
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
    )
    response = _call(lambda: get_client().models.generate_content(
        model=GEN_MODEL,
        contents=prompt,
        config=config,
    ))

    # 안전 필터에 걸리거나 하면 예외 없이 text가 비어서 온다. 빈 문자열을 정상 답으로 넘기지 않는다.
    text = response.text
    if not text or not text.strip():
        raise LLMError("empty", "Gemini가 빈 답변을 돌려줬어.")
    return text.strip()


# ---------- 임베딩 ----------

def _normalize(vector):
    """벡터 길이를 1로 맞춘다. 그러면 코사인 유사도 = 내적이 되어 비교가 단순해진다."""
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0:
        return vector
    return [x / norm for x in vector]


def embed(texts, task_type="RETRIEVAL_DOCUMENT"):
    """문자열 리스트를 임베딩 벡터 리스트로 바꾼다. 입력 순서 = 출력 순서.

    task_type:
      - "RETRIEVAL_DOCUMENT": 검색 대상 문서(게시글 chunk)를 저장할 때
      - "RETRIEVAL_QUERY"   : 사용자의 질문을 검색어로 쓸 때
    같은 모델이라도 문서/질문 용도를 알려주면 검색 정확도가 더 좋아진다.

    문자열 하나만 넘겨도 되고, 그때도 결과는 [벡터] 형태의 리스트다.
    """
    if isinstance(texts, str):
        texts = [texts]
    if not texts:
        return []

    config = types.EmbedContentConfig(
        task_type=task_type,
        output_dimensionality=EMBED_DIM,
    )

    vectors = []
    # 한 요청에 넣을 수 있는 개수에 상한이 있어서 나눠 보낸다.
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start:start + EMBED_BATCH_SIZE]
        response = _call(lambda: get_client().models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=config,
        ))
        for item in response.embeddings:
            vectors.append(_normalize(item.values))

    if len(vectors) != len(texts):
        raise LLMError("empty", "임베딩 개수가 입력 개수와 달라.")
    return vectors


# ---------- 직접 실행 시 호출 확인 ----------

if __name__ == "__main__":
    print(f"생성 모델: {GEN_MODEL} / 임베딩 모델: {EMBED_MODEL} ({EMBED_DIM}차원)")
    try:
        answer = generate("한 문장으로 답해: 운영체제에서 페이지 폴트란?")
        print("[generate]", answer)

        doc_vec = embed("fork 후 printf가 두 번 찍히는 이유", "RETRIEVAL_DOCUMENT")[0]
        query_vec = embed("printf 출력이 중복돼요", "RETRIEVAL_QUERY")[0]
        similarity = sum(a * b for a, b in zip(doc_vec, query_vec))  # 정규화했으니 내적 = 코사인 유사도
        print(f"[embed] 길이 {len(doc_vec)}, 문서-질문 유사도 {similarity:.3f}")
    except LLMError as e:
        print(f"[실패] {e.kind}: {e.message}")
