# -*- coding: utf-8 -*-
"""사용자 설정 파일. 관심 종목과 갱신 주기를 여기서 바꾸면 됩니다."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

# 시장 지수 (yfinance 티커)
INDICES = {
    "KOSPI": "^KS11",
    "KOSDAQ": "^KQ11",
    "NASDAQ": "^IXIC",
}

# 시가총액 상위 몇 개를 자동으로 포함할지
TOP_N_KOSPI = 20
TOP_N_KOSDAQ = 10
TOP_N_NASDAQ = 20

# 관심 종목 (자유롭게 추가/삭제)
#  - 국내: 6자리 종목코드 (예: "005930" 삼성전자)
#  - 미국: 티커 (예: "AAPL")
WATCHLIST_KR = ["005930", "000660", "035420", "035720"]
WATCHLIST_US = ["AAPL", "NVDA", "TSLA"]

# 과거 데이터를 몇 년치 가져올지
HISTORY_YEARS = 5

# 예측 기간 (거래일 기준)
HORIZONS = [5, 20]

# 장중 시세 갱신 주기 (분)
INTRADAY_REFRESH_MIN = 10

# (선택) 나중에 키를 발급받으면 넣으세요. 없어도 동작합니다.
DART_API_KEY = ""      # https://opendart.fss.or.kr  (무료) -> 영업이익·공시 정확도 향상
