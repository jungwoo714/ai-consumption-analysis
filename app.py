#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AI 소비습관 분석용 Gemini API 로컬 서버 (Python 표준 라이브러리만 사용)."""
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
import json, os, re

ROOT = Path(__file__).resolve().parent
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))
DEFAULT_MODEL = "gemini-3.5-flash-lite"
MAX_BODY_BYTES = 20000
RATE_LIMIT_WINDOW_SECONDS = 60
RATE_LIMIT_MAX_REQUESTS = 8
_REQUEST_LOG = {}

def load_env_file():
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value

def safe_summary(payload):
    summary = payload.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("소비 분석 요약 데이터가 없습니다.")

    def number(value, label):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label} 값이 올바르지 않습니다.")
        if value < 0 or value > 10**12:
            raise ValueError(f"{label} 값의 범위가 올바르지 않습니다.")
        return round(value, 2)

    count = int(number(summary.get("transactionCount"), "거래 건수"))
    if count <= 0:
        raise ValueError("분석할 거래 데이터가 없습니다.")
    cats_in, months_in = summary.get("categories", []), summary.get("monthly", [])
    if not isinstance(cats_in, list) or not isinstance(months_in, list):
        raise ValueError("카테고리 또는 월별 데이터 형식이 올바르지 않습니다.")
    if len(cats_in) > 10 or len(months_in) > 36:
        raise ValueError("전송할 분석 항목이 너무 많습니다.")

    categories = []
    for item in cats_in:
        if isinstance(item, dict):
            categories.append({
                "category": str(item.get("category", "기타"))[:40],
                "amount": number(item.get("amount", 0), "카테고리 지출"),
                "sharePercent": number(item.get("sharePercent", 0), "카테고리 비중")
            })
    monthly = []
    for item in months_in:
        if isinstance(item, dict):
            month = str(item.get("month", ""))[:7]
            if re.fullmatch(r"\d{4}-\d{2}", month):
                monthly.append({"month": month, "amount": number(item.get("amount", 0), "월별 지출")})
    return {
        "transactionCount": count,
        "totalSpend": number(summary.get("totalSpend"), "총 지출"),
        "averageTransaction": number(summary.get("averageTransaction"), "평균 지출"),
        "categories": categories, "monthly": monthly, "currency": "KRW"
    }

def call_gemini(summary):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Gemini API 키가 없습니다. .env 파일에 GEMINI_API_KEY=발급받은키 형식으로 입력한 뒤 서버를 다시 실행하세요.")
    model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    prompt = f"""
너는 한국어 개인 소비습관 분석 코치다. 아래 집계 통계에 근거해 소비 습관을 분석하라.
{json.dumps(summary, ensure_ascii=False, indent=2)}

답변 원칙:
- 가장 큰 지출 카테고리와 비중, 월별 변화가 있으면 금액과 함께 설명한다.
- 실행 가능한 절약 방법 3가지를 제안한다.
- 다음 달 예산 설정에 참고할 목표를 제안하되, 소득·고정비 정보가 없으므로 무리한 저축액을 단정하지 않는다.
- 월별 데이터가 부족하면 예측을 확정적으로 말하지 않는다.
- 한국어로 제목, 짧은 문단, 번호 목록을 사용한다. 데이터에 없는 사실을 추측하거나 금융상품 가입을 권유하지 않는다.
"""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.6, "maxOutputTokens": 900}}
    req = Request(url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                  headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                  method="POST")
    try:
        with urlopen(req, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        try:
            detail = json.loads(exc.read().decode("utf-8"))
            msg = detail.get("error", {}).get("message", "Gemini API 요청 오류")
        except Exception:
            msg = "Gemini API 요청 오류"
        if exc.code in (401, 403):
            raise RuntimeError("API 키 인증 실패: AI Studio 키와 .env 설정을 확인하세요.")
        if exc.code == 404:
            raise RuntimeError("선택한 Gemini 모델을 사용할 수 없습니다. .env의 GEMINI_MODEL 값을 확인하세요.")
        if exc.code == 429:
            raise RuntimeError("무료 사용량 또는 요청 한도에 도달했습니다. 잠시 후 다시 시도하세요.")
        raise RuntimeError(f"Gemini API 오류(HTTP {exc.code}): {msg[:250]}")
    except URLError:
        raise RuntimeError("Google Gemini 서버에 연결할 수 없습니다. 인터넷 연결을 확인하세요.")
    candidates = data.get("candidates", [])
    parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
    answer = "\n".join(p.get("text", "") for p in parts if p.get("text"))
    if not answer.strip():
        raise RuntimeError("Gemini 응답에서 텍스트를 찾을 수 없습니다.")
    return answer.strip()

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)
    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()
    def do_GET(self):
        if self.path == "/healthz":
            self.send_json(200, {"status": "ok"})
            return
        super().do_GET()

    def _rate_limited(self):
        import time
        now = time.time()
        ip = self.client_address[0]
        recent = [t for t in _REQUEST_LOG.get(ip, []) if now - t < RATE_LIMIT_WINDOW_SECONDS]
        if len(recent) >= RATE_LIMIT_MAX_REQUESTS:
            _REQUEST_LOG[ip] = recent
            return True
        recent.append(now)
        _REQUEST_LOG[ip] = recent
        return False

    def do_POST(self):
        if self.path != "/api/ai-advice":
            self.send_error(404, "Not Found")
            return
        try:
            if self._rate_limited():
                self.send_json(429, {"error": "요청이 너무 많습니다. 잠시 후 다시 시도해 주세요."})
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY_BYTES:
                self.send_json(413, {"error": "요청 데이터 크기가 올바르지 않습니다."})
                return
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            advice = call_gemini(safe_summary(payload))
            self.send_json(200, {"advice": advice})
        except (ValueError, json.JSONDecodeError) as exc:
            self.send_json(400, {"error": str(exc) or "요청 데이터 형식이 올바르지 않습니다."})
        except RuntimeError as exc:
            self.send_json(502, {"error": str(exc)})
        except Exception:
            self.send_json(500, {"error": "서버 내부 오류가 발생했습니다. 명령 프롬프트의 오류 메시지를 확인하세요."})
    def send_json(self, status, data):
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

if __name__ == "__main__":
    load_env_file()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print("=" * 54)
    print("AI 소비습관 분석 홈페이지 서버 실행")
    print(f"서버 바인딩: {HOST}:{PORT}")
    print(f"로컬 접속: http://127.0.0.1:{PORT}")
    print(f"Gemini 모델: {os.environ.get('GEMINI_MODEL', DEFAULT_MODEL)}")
    print("종료하려면 이 창에서 Ctrl + C")
    print("=" * 54)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n서버를 종료합니다.")
    finally:
        server.server_close()
