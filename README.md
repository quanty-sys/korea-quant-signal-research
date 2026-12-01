# KIS 퀀트 자동매매 시스템
한국투자증권 Open API(모의투자)로 **유니버스 구성 → 시장 국면 판별 → 팩터 점수 → 이벤트 탐지 → 목표 비중 → 주문·체결 확인 → 텔레그램 알림**까지 자동화한 시스템입니다.
2026년 9~10월 단국대 경영경제대학 모의투자 대회(1억 원 계좌)에 실제로 투입해 운영했습니다.

## 시스템 구조
```
universe.py (187종목)  ──▶  data_layer.py (yfinance)
                                   │
          regime.py (상승/중립/하락/고변동성)  ──▶  factors.py (모멘텀·단기반전·저변동성·업종모멘텀)
                                   │
          events.py (이벤트 탐지·검증)  ◀──  research_engine.py (과거 이벤트 성과 DB)
                                   │
          portfolio.py (목표 비중) + etf_overlay.py (변동성 타겟팅 ETF/현금)
                                   │
          order_engine.py (주문 수량) ──▶ kis_api.py (주문·잔고·체결 확인)
                                   │
          notifier.py (텔레그램)  ◀──  scheduler.py (장중 1시간 루프) / main.py (리밸런싱)
```

## 파일 구성
**실전 매매**
| 파일 | 역할 |
|---|---|
| `config.py` | 모든 설정값. `[문헌근거]`(학술 근거)와 `[TODO-검증]`(재검증 필요)을 구분해 표시 |
| `universe_snapshot.py` / `universe.py` / `industry_map.py` | 종목 리스트, yfinance 유효성 검증, 업종 분류 |
| `data_layer.py` | 가격 데이터 다운로드 (연구용 장기 데이터와 실전용 최근 데이터 분리) |
| `regime.py` | 코스피 이동평균·수익률·VIX로 시장 국면 판별 |
| `factors.py` | 4개 팩터 점수 (Jegadeesh & Titman 1993, Jegadeesh 1990 등) |
| `events.py` | 거래량 급증·가격 충격·신고가 돌파·급락 후 반등 탐지 |
| `portfolio.py` | 목표 비중 계산, 비중 상한 초과분 재분배, 리밸런싱 주문 |
| `etf_overlay.py` | 변동성 타겟팅으로 ETF·현금 비중 결정 |
| `order_engine.py` | 목표 비중 차이 → 실제 주문 수량 (현금·보유량 한도 체크) |
| `kis_api.py` | 인증(토큰 캐싱), 잔고·매수가능금액 조회, 주문, 체결 확인 |
| `notifier.py` | 텔레그램 알림 (주문, 1시간 수익률, 이벤트) |
| `main.py` | 주간 리밸런싱 파이프라인 `run_daily_pipeline()` |
| `scheduler.py` | 장중 루프 `run_market_hours_loop()` (이벤트 스캔·PnL·잔고 대사) |

**연구·진단 (실전 매매와 분리)**
| 파일 | 역할 |
|---|---|
| `research_engine.py` | 10년치 과거 이벤트 성과 DB 생성 → [논문 연구](https://github.com/quanty-sys/korea-quant-signal-research)의 원자료 |
| `event_diagnostics.py` | 오늘 이벤트가 왜 통과/탈락했는지, 월평균 매수 빈도 진단 |
| `conditional_event_study.py` | "반응 확인 후 매수" 가설 검증 (플라시보 대비, 기각됨) |
| `rebalance_schedule_study.py` | 남은 대회 기간의 리밸런싱 횟수·시점 비교 백테스트 |
| `market_analog.py` | 과거 유사 국면 탐색 (walk-forward, 매매 신호로는 미사용) |
| `position_manager.py` | 매도 이벤트 엔진 (실전 사고 후 비활성화, 기록용) |

## 설계 원칙
- **숫자를 임의로 정하지 않는다**: 파라미터마다 문헌 근거 또는 검증 필요 여부를 표시하고, 이벤트 비중은 과거 (이벤트 × 국면) 중앙값에서 거래비용을 뺀 기대 순알파로 결정
- **주문 접수 ≠ 체결**: `CREATED → SUBMITTED → ACCEPTED → FILL_CHECK → FILLED / PARTIAL / FAILED / UNKNOWN`
- **매도 체결 확인 후 매수**: 매도 → 잔고 재조회 → 갱신된 현금으로 매수 수량 재계산
- **불확실하면 주문하지 않는다**: 잔고 조회 실패 시 그 사이클의 리밸런싱을 건너뜀
- `DRY_RUN`(기본값 True) / LIVE 완전 분리

## 실전 운영 중 발견하고 고친 문제
| 문제 | 원인 | 해결 |
|---|---|---|
| Colab 재시작마다 리밸런싱 중복 실행 | "오늘 리밸런싱 여부"가 메모리에만 있었음 | 파일 기반 저장 (`last_rebalance_date.json`) |
| 종목당 이중 주문 → 일일 주문 한도(20건) 초과, 방어용 ETF 미편입 | 잔고는 6자리 코드, 시스템은 `.KS/.KQ` 코드 사용 | `resolve_ticker()`로 코드 정규화 |
| 체결 확인 불가 | 모의투자 체결조회 응답 구조가 문서에 없음 | 실제 주문 raw 응답 분석 → 주문 직전 스냅샷 대비 **누적 체결량 델타**로 판정 |
| 현금 22~59%가 투자되지 않음 | ① 매도 전 현금으로 매수 수량 계산 ② 상한 초과분이 한 종목에만 재분배 ③ 자투리 비중이 최소 거래 단위에 걸림 | 매도 후 재계산, water-filling 재분배, 목표 0%면 전량 청산 → **투자 비중 97.5%** 달성 |
| 주문가능현금이 1억으로 고정 표시 | 예수금 필드가 당일 매수를 반영하지 않음 | 매수가능조회 API(`ord_psbl_cash`)로 교체 |
| "총자산 1억, 보유 없음" 가짜 알림 | 조회 실패값 0을 기본값으로 덮어씀 (`0 or 1억`) | 실패 플래그 추가, 실패 시 스킵 |
| 보유 종목 대량 매도 | 적용 가능한 검사가 1개뿐이면 그 하나로 매도 점수 100점 | 최소 검사 수 도입 → 이후 매도 엔진 자체 제거 |
| 같은 이벤트 알림 중복 발송 | 루프가 끝나야 "본 이벤트" 저장 | 이벤트마다 즉시 저장 |
| 소표본 이벤트에 최대 비중 베팅 가능 | 대체 통계의 표본 수를 재확인하지 않음 | 신뢰 표본 미달이면 판단 보류 |

## 결과와 회고
- 대회 최종 수익률 **−13%**
- 진단 결과 실전 이벤트 대부분이 거래비용 차감 후 기대 순알파 기준을 넘지 못함 → 대회 중 이벤트 매수를 **알림 전용**으로 전환하고 팩터 리밸런싱(주 1회)만 유지
- 이 결과를 계기로 신호의 유효성을 체계적으로 검증한 것이 [korea-quant-signal-research](https://github.com/quanty-sys/korea-quant-signal-research)

## 실행 방법 (Google Colab)
```python
!pip install -q -r requirements.txt
from google.colab import userdata
import main, scheduler

keys = dict(
    kis_app_key=userdata.get("KIS_APP_KEY"),
    kis_app_secret=userdata.get("KIS_APP_SECRET"),
    kis_account_no=userdata.get("KIS_ACCOUNT_NO"),
    telegram_token=userdata.get("TELEGRAM_BOT_TOKEN"),
    telegram_chat_id=userdata.get("TELEGRAM_CHAT_ID"),
)
main.run_daily_pipeline(**keys)                                  # 주간 리밸런싱
scheduler.run_market_hours_loop(**keys, include_rebalance=False) # 매일 장중 루프
```
> API 키는 코드에 쓰지 않고 Colab Secrets에서 읽습니다. `config.DRY_RUN = True`(기본값)면 실제 주문 없이 신호와 알림만 생성합니다.

초기 설계 메모와 파라미터별 근거는 [docs/DEVELOPMENT_NOTES.md](docs/DEVELOPMENT_NOTES.md)에 있습니다.

> 모의투자 환경에서 개발·검증한 코드이며 투자 권유 목적이 아닙니다.
