# -*- coding: utf-8 -*-
"""자동 갱신 스케줄러. 켜두면 알아서 데이터를 갱신합니다.

  - 장중(국내 09:00~15:40, 미국 22:30~06:00 한국시간): config.INTRADAY_REFRESH_MIN 분마다 최신가 + 뉴스 갱신
  - 매일 16:30(국내 장 마감 후), 07:00(미국 장 마감 후): 전체 재분석·예측
  - 실행 직후 결과가 없거나 12시간 이상 지났으면 바로 전체 갱신

사용: python run_updater.py          (계속 실행)
      python run_updater.py --once   (전체 갱신 1회만)
      python run_updater.py --intraday (장중 갱신 1회만)
      python run_updater.py --scan     (전 종목 스캔 1회)
"""
import datetime as dt
import logging
import sys
import time
from zoneinfo import ZoneInfo

import config
from analyzer import pipeline

KST = ZoneInfo("Asia/Seoul")
FULL_TIMES = [(16, 30), (7, 0)]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(),
                              logging.FileHandler(config.DATA_DIR / "updater.log", encoding="utf-8")])
log = logging.getLogger("updater")


def in_market_hours(now: dt.datetime) -> bool:
    t = now.hour * 60 + now.minute
    wd = now.weekday()
    kr = wd < 5 and 9 * 60 <= t <= 15 * 60 + 40
    # 미국장: 한국시간 화~토 새벽 포함
    us = (wd < 5 and t >= 22 * 60 + 30) or (1 <= wd <= 5 and t <= 6 * 60)
    return kr or us


def safe_full():
    try:
        pipeline.full_update(progress=lambda m: log.info("[전체 갱신] %s", m))
    except Exception:  # noqa: BLE001
        log.exception("전체 갱신 실패")


def main():
    if "--once" in sys.argv:
        safe_full()
        return
    if "--scan" in sys.argv:  # 전 종목 스캔 (오래 걸림)
        from analyzer import scan
        scan.run(progress=lambda m: log.info("[전 종목 스캔] %s", m))
        return
    if "--intraday" in sys.argv:  # GitHub Actions용: 장중 1회 갱신
        if not pipeline.load(pipeline.PRICES):
            safe_full()
            return
        q = pipeline.intraday_update()
        log.info("장중 시세 갱신: %d종목", len(q))
        res = pipeline.load(pipeline.RESULTS)
        if res:
            pipeline.update_news(res["universe"])
        return
    res = pipeline.load(pipeline.RESULTS)
    if not res or (dt.datetime.now() - res["updated"]).total_seconds() > 12 * 3600:
        safe_full()
    last_intraday = 0.0
    done_today = set()
    log.info("스케줄러 시작. 종료하려면 이 창을 닫거나 Ctrl+C")
    while True:
        now = dt.datetime.now(KST)
        for hh, mm in FULL_TIMES:
            key = (now.date(), hh, mm)
            if key not in done_today and (now.hour, now.minute) >= (hh, mm) and now.hour == hh:
                done_today.add(key)
                safe_full()
        if in_market_hours(now) and time.time() - last_intraday >= config.INTRADAY_REFRESH_MIN * 60:
            last_intraday = time.time()
            try:
                q = pipeline.intraday_update()
                log.info("장중 시세 갱신: %d종목", len(q))
                res = pipeline.load(pipeline.RESULTS)
                if res:
                    pipeline.update_news(res["universe"])
            except Exception:  # noqa: BLE001
                log.exception("장중 갱신 실패")
        time.sleep(30)


if __name__ == "__main__":
    main()
