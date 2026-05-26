# IVT Strategy Summary

## 0. 한 줄 요약

**논문 복제 → 1주 alpha 지속성/어닝 시즌 alpha 확인 → 56개 SKEW 계열 signal 검증 → PCR residual 2개 feature 선택 → walk-forward Ridge score 생성 → S&P 500 bearish-only enhanced index overlay → threshold 2.5 채택**

---

## 1. 연구 출발점

| 구분 | 핵심 |
|---|---|
| 원 논문 | Xing, Zhang, Zhao (2010) |
| 핵심 신호 | `SKEW = IV(OTM put) - IV(ATM call)` |
| 경제적 해석 | OTM put 수요 증가 = 개별 종목 하방 정보/보험 수요 증가 |
| 논문 결론 | High-SKEW 종목은 이후 underperform |
| 전략화 포인트 | 단기 하방 정보가 주가에 반영되기 전, 인덱스 내부 비중 조정 |

---

## 2. Phase 1: 논문 복제 결과 기입 위치

아래 결과는 Phase 1 재실행 후 채운다.

예상 위치:

```text
S:\파트타이머\@@개발_파트타이머\최우영\Request\IVT\data\result\phase1
S:\파트타이머\@@개발_파트타이머\최우영\Request\IVT\data\result\phase1\weekly
S:\파트타이머\@@개발_파트타이머\최우영\Request\IVT\data\result\phase1\daily
```

| 테스트 | 목적 | 결과 파일 | 핵심 결과 |
|---|---|---|---|
| Table 1 | SKEW 기초통계 재현 | `TBD` | `TBD` |
| Table 2 | Fama-MacBeth: SKEW 계수 < 0 확인 | `TBD` | `TBD` |
| Table 3 | Low-SKEW minus High-SKEW alpha 확인 | `TBD` | `TBD` |
| Table 4 | 1주 및 n주 alpha 지속성 확인 | `TBD` | `TBD` |
| Table 5 | 어닝 시즌 UE/SUE 차이 확인 | `TBD` | `TBD` |
| Table 7 | 정보거래자/유동성 interaction 확인 | `TBD` | `TBD` |

전략 연결에 필요한 핵심 빈칸:

```text
1주 alpha 지속성: TBD
n주 alpha decay: TBD
어닝 시즌 UE/SUE: TBD
```

---

## 3. 전략으로 이어지는 논리

```text
OTM put IV 상승
→ SKEW 상승
→ 정보거래자/하방 보험 수요 반영
→ 이후 단기 underperformance
→ S&P 500 내부에서 해당 종목 underweight
```

전략화 판단:

| 논문 복제 로직 | 전략 구현 판단 |
|---|---|
| High-SKEW 이후 수익률 하락 | High-score 종목을 덜 보유 |
| alpha가 단기 지속 | tilt 보유기간을 제한 |
| 어닝 시즌 alpha 존재 | 단순 noise보다 정보 기반 신호로 해석 |
| Long-short alpha 검증 | 실제 운용은 long-only index overlay로 변환 |

---

## 4. Feature Universe: 논문 지표에서 전략 지표로 확장

### 4.1 원 논문에서 사용한 핵심 지표

원 논문의 핵심 설명변수는 단순하다.

```text
SKEW = IV(OTM put) - IV(ATM call)
```

구성:

| 원 논문 지표 | 정의 | 의미 |
|---|---|
| `SKEW_base` | OTM put IV - ATM call IV | 개별 종목 하방 보험 수요 |
| OTM put | moneyness 0.80~0.95 중 0.95에 가까운 put | downside protection 가격 |
| ATM call | moneyness 0.95~1.05 중 1.00에 가까운 call | 기준 IV |

원 논문 분석 방식:

```text
주별 SKEW 계산
→ Fama-MacBeth 회귀
→ Low-SKEW / High-SKEW 분위 포트폴리오
→ 이후 수익률, alpha, 어닝 서프라이즈 확인
```

즉, 원 논문은 기본적으로 **SKEW level 하나**가 미래 수익률을 설명하는지 검증했다.

### 4.2 전략화하면서 추가한 지표: 산출 로직

실제 일별 enhanced index 전략에서는 원 논문의 `SKEW_base` 하나만 쓰지 않는다. 먼저 SKEW를 측정하는 **4개 기반 시계열**을 만들고, 그 각각에서 Z-score, 변화율, 가속도, 지속성 지표를 파생한다. 이후 SKEW 외 옵션 정보인 PCR, IV-RV를 residual 형태로 추가한다.

### 4.2.0 SKEW 측정 방식 4개

| 기반 시계열 | 산출식 | 원천 | 의미 |
|---|---|---|---|
| `SKEW_base` | `IV(OTM put) - IV(ATM call)` | 원 논문 방식 | 가장 기본적인 개별 종목 하방 스큐 |
| `SKEW_VW` | `VW_IV(OTM put basket) - VW_IV(ATM call basket)` | 거래량 가중 옵션 basket | 실제 거래가 많이 실린 스큐 |
| `VS_base` | `SKEW_base / VIX` | `SKEW_base` + VIX | 시장 전체 공포를 나눈 개별 스큐 |
| `VS_VW` | `SKEW_VW / VIX` | `SKEW_VW` + VIX | 거래량 가중 스큐의 VIX 정규화 |

각 기반 시계열의 의미:

```text
SKEW_base:
  원 논문과 동일한 정의.
  OTM put 1개와 ATM call 1개를 골라 IV 차이를 계산.

SKEW_VW:
  moneyness 구간 내 여러 옵션을 사용.
  volume-weighted IV로 계산해 실제 거래가 집중된 옵션을 더 반영.

VS_base:
  SKEW_base를 VIX로 나눈 값.
  시장 전체 변동성/공포가 높은 날의 공통 효과를 완화.

VS_VW:
  SKEW_VW를 VIX로 나눈 값.
  거래량 가중 스큐와 시장 공포 보정을 동시에 반영.
```

### 4.2.1 4개 기반에서 파생한 지표 한눈에 보기

아래 지표들은 `* ∈ {base, VW, VSb, VSvw}`에 대해 반복 생성된다.

`*`는 4개 기반 시계열을 의미한다.

```text
* ∈ {base, VW, VSb, VSvw}
base = SKEW_base
VW   = SKEW_VW
VSb  = SKEW_base / VIX
VSvw = SKEW_VW / VIX
```

| 분류 | 산출 지표 | 산출 로직 | 기간/파라미터 | 비고 |
|---|---|---|---|---|
| Z-score | `ZS_*_63/126/252/504`, `ZS_*_EWMA` | `(x - rolling_mean) / rolling_std` | 63, 126, 252, 504일, EWMA span 63 | 종목별 과거분포 대비 extreme |
| 변화율 | `RoC_*_1/5/10/21` | `(x_t - x_t-k) / rolling_std` | k=1, 5, 10, 21일 | SKEW 급등/급락 |
| 가속도 | `Acc_*_1` | `(Δx_t - Δx_t-1) / rolling_std(Δx)` | 1일 변화율의 변화, 21일 std | 변화 속도 증가 |
| 지속성 | `Streak_*_3/5/7` | 연속 상승/하락 일수 | 3, 5, 7일 | 며칠 연속 압력이 이어지는지 |

### 4.2.2 SKEW 외 추가 옵션 지표 한눈에 보기

| 분류 | 산출 지표 | 산출 로직 | 기간/파라미터 | 비고 |
|---|---|---|---|---|
| Put-call volume | `PCR_5d`, `PCR_21d` | `put_volume / call_volume`의 EWMA | EWMA 5일, 21일 | 거래량 기반 put 수요 |
| PCR residual | `PCR_resid_base`, `PCR_resid_VW` | `PCR_norm ~ ZS_252` 회귀 잔차 / residual std | PCR norm 252일, OLS 504일 | 최종 선택 feature |
| IV-RV spread | `IV_RV_spread` | `IV_ATM - RV_21d` | RV 21일, 연율화 | 옵션 IV와 실현변동성 괴리 |
| IV-RV residual | `IVRVspread_resid_base`, `IVRVspread_resid_VW` | `IV_RV_spread ~ ZS_252` 회귀 잔차 / residual std | OLS 504일 | SKEW 독립 IV-RV 성분 |

#### 4.2.3 Z-score 계열

각 SKEW 기반 시계열 `x`에 대해 종목별 rolling z-score를 계산한다.

```text
ZS_w(t) = [x(t) - mean{x(t-1 ... t-w)}] / std{x(t-1 ... t-w)}
```

| 지표 | Lookback |
|---|---|
| `ZS_*_63` | 63 거래일 |
| `ZS_*_126` | 126 거래일 |
| `ZS_*_252` | 252 거래일 |
| `ZS_*_504` | 504 거래일 |
| `ZS_*_EWMA` | EWMA span 63 |

주의:

```text
rolling mean/std는 t-1까지의 과거 데이터만 사용.
당일 t의 값을 평균/표준편차 계산에 넣지 않아 look-ahead 방지.
```

#### 4.2.4 RoC: Rate of Change

SKEW가 며칠 사이 얼마나 변했는지를 본다.

```text
RoC_k(t) = [x(t) - x(t-k)] / rolling_std{x}
```

| 지표 | 변화 기간 k | 정규화 window |
|---|---:|---:|
| `RoC_*_1` | 1 거래일 변화 | `max(21, 1×3) = 21` |
| `RoC_*_5` | 5 거래일 변화 | `max(21, 5×3) = 21` |
| `RoC_*_10` | 10 거래일 변화 | `max(21, 10×3) = 30` |
| `RoC_*_21` | 21 거래일 변화 | `max(21, 21×3) = 63` |

해석:

```text
level이 높은 종목뿐 아니라
최근 1일/5일/10일/21일 동안 SKEW가 급등한 종목을 포착.
```

#### 4.2.5 Acceleration

SKEW 변화율의 변화, 즉 변화 속도가 더 빨라지는지를 본다.

```text
Acc_1(t) = [(x(t) - x(t-1)) - (x(t-1) - x(t-2))] / rolling_std{daily_diff}
```

| 지표 | 기간 | 정규화 |
|---|---|---|
| `Acc_*_1` | 1일 변화율의 변화 | 21 거래일 rolling std |

#### 4.2.6 Streak

SKEW가 며칠 연속 상승/하락했는지를 계산한다.

```text
raw_streak(t):
  x(t) > x(t-1) → +연속 상승일수
  x(t) < x(t-1) → -연속 하락일수
  같거나 결측 → 0 또는 NaN
```

| 지표 | 산출 기준 |
|---|---|
| `Streak_*_3` | 3일 이상 연속 상승이면 양수, 3일 이상 하락이면 음수 |
| `Streak_*_5` | 5일 이상 연속 상승/하락 |
| `Streak_*_7` | 7일 이상 연속 상승/하락 |

해석:

```text
1일 급등이 아니라
SKEW 상승 압력이 며칠 동안 지속되는지 확인.
```

#### 4.2.7 PCR residual

PCR은 put 거래량과 call 거래량의 비율이다.

```text
PCR_raw(t) = put_volume(t) / call_volume(t)
PCR_5d     = EWMA_5(PCR_raw)
PCR_21d    = EWMA_21(PCR_raw)
PCR_norm   = rolling z-score of PCR_21d, 252d window
```

그 다음 PCR에서 SKEW 공통 성분을 제거한다.

```text
PCR_norm(t) = a + b × ZS_252(t) + residual(t)
PCR_resid   = residual / rolling_std(residual, 504d)
```

| 지표 | 기준 SKEW |
|---|---|
| `PCR_resid_base` | `ZS_base_252`로 residualization |
| `PCR_resid_VW` | `ZS_VW_252`로 residualization |

중요:

```text
최종 전략에 선택된 feature는 이 PCR residual 2개.
즉, 최종 전략은 SKEW 가격 정보 자체보다
SKEW로 설명되지 않는 put-call 거래량 불균형을 사용.
```

#### 4.2.8 IV-RV residual

옵션 내재변동성과 실현변동성의 차이를 계산한다.

```text
RV_21d        = std(log return, past 21 trading days) × sqrt(252)
IV_RV_spread  = IV_ATM - RV_21d
```

그 다음 SKEW 공통 성분을 제거한다.

```text
IV_RV_spread(t) = a + b × ZS_252(t) + residual(t)
IVRV_resid      = residual / rolling_std(residual, 504d)
```

| 지표 | 기준 SKEW |
|---|---|
| `IVRVspread_resid_base` | `ZS_base_252`로 residualization |
| `IVRVspread_resid_VW` | `ZS_VW_252`로 residualization |

### 4.2.9 최종 확인 Feature 전체 목록

Step 10에서 최종적으로 확인한 feature universe는 아래 56개다.

| 구분 | Feature prefix / 이름 | 세부 feature | 개수 |
|---|---|---|---:|
| SKEW base level | `ZS_base_*` | `ZS_base_63`, `ZS_base_126`, `ZS_base_252`, `ZS_base_504`, `ZS_base_EWMA` | 5 |
| SKEW base 변화율 | `RoC_base_*` | `RoC_base_1`, `RoC_base_5`, `RoC_base_10`, `RoC_base_21` | 4 |
| SKEW base 가속도 | `Acc_base_*` | `Acc_base_1` | 1 |
| SKEW base 지속성 | `Streak_base_*` | `Streak_base_3`, `Streak_base_5`, `Streak_base_7` | 3 |
| SKEW VW level | `ZS_VW_*` | `ZS_VW_63`, `ZS_VW_126`, `ZS_VW_252`, `ZS_VW_504`, `ZS_VW_EWMA` | 5 |
| SKEW VW 변화율 | `RoC_VW_*` | `RoC_VW_1`, `RoC_VW_5`, `RoC_VW_10`, `RoC_VW_21` | 4 |
| SKEW VW 가속도 | `Acc_VW_*` | `Acc_VW_1` | 1 |
| SKEW VW 지속성 | `Streak_VW_*` | `Streak_VW_3`, `Streak_VW_5`, `Streak_VW_7` | 3 |
| VS base level | `ZS_VSb_*` | `ZS_VSb_63`, `ZS_VSb_126`, `ZS_VSb_252`, `ZS_VSb_504`, `ZS_VSb_EWMA` | 5 |
| VS base 변화율 | `RoC_VSb_*` | `RoC_VSb_1`, `RoC_VSb_5`, `RoC_VSb_10`, `RoC_VSb_21` | 4 |
| VS base 가속도 | `Acc_VSb_*` | `Acc_VSb_1` | 1 |
| VS base 지속성 | `Streak_VSb_*` | `Streak_VSb_3`, `Streak_VSb_5`, `Streak_VSb_7` | 3 |
| VS VW level | `ZS_VSvw_*` | `ZS_VSvw_63`, `ZS_VSvw_126`, `ZS_VSvw_252`, `ZS_VSvw_504`, `ZS_VSvw_EWMA` | 5 |
| VS VW 변화율 | `RoC_VSvw_*` | `RoC_VSvw_1`, `RoC_VSvw_5`, `RoC_VSvw_10`, `RoC_VSvw_21` | 4 |
| VS VW 가속도 | `Acc_VSvw_*` | `Acc_VSvw_1` | 1 |
| VS VW 지속성 | `Streak_VSvw_*` | `Streak_VSvw_3`, `Streak_VSvw_5`, `Streak_VSvw_7` | 3 |
| PCR residual | `PCR_resid_*` | `PCR_resid_base`, `PCR_resid_VW` | 2 |
| IV-RV residual | `IVRVspread_resid_*` | `IVRVspread_resid_base`, `IVRVspread_resid_VW` | 2 |
| **합계** |  |  | **56** |

요약하면:

```text
SKEW 기반 4개 × (ZS 5 + RoC 4 + Acc 1 + Streak 3) = 52개
PCR residual 2개
IV-RV residual 2개
총 56개
```

## 5. 현재 전략의 핵심: PCR Residual

### 5.1 왜 SKEW 자체가 아니라 PCR residual인가

초기 아이디어는 SKEW 자체를 직접 쓰는 것이다. 하지만 Step 10의 단독 signal 검증 결과, 최종적으로 가장 강한 alpha source는 **SKEW level 자체가 아니라 SKEW로 설명되지 않는 put-call volume imbalance**였다.

핵심 정의:

```text
SKEW = 옵션 가격에 반영된 하방 보험 수요
PCR  = 옵션 거래량에 반영된 put/call 수요 불균형

PCR residual
  = PCR 중 SKEW로 이미 설명되는 부분을 제거한 잔차
  = 가격 스큐에 아직 완전히 반영되지 않은 거래량 기반 정보
```

전략적 해석:

```text
단순히 "put IV가 비싸다"를 사는/파는 전략이 아님.
가격 스큐로 설명되지 않는 put 거래 수요의 비정상적 증가를 포착.
즉, 옵션 가격보다 옵션 거래량 쪽에 남아 있는 하방 정보 성분을 사용.
```

### 5.2 단독 Signal Threshold Grid

Step 10에서 각 signal을 `2.1~3.0` threshold grid로 단독 백테스트했다.

테스트 방식:

```text
각 signal별:
  threshold = 2.1, 2.2, ..., 3.0
  signal > +threshold → bearish/underweight 후보
  signal < -threshold → bullish/overweight 후보 후보군으로도 검증
  비용 차감 후 초과수익, stability, trade count, drawdown 확인
```

평가 기준:

| 기준 | 설명 |
|---|---|
| Net excess return | 비용 차감 후 초과수익 |
| Threshold stability | 한 threshold 한 점이 아니라 인접 구간 안정성 |
| Positive year ratio | 연도별 양수 성과 빈도 |
| Worst year | 특정 연도 tail risk |
| Trade count | 운용 가능성 및 비용 민감도 |

선택 원칙:

```text
단일 threshold 한 점에서만 튀는 signal은 낮게 평가.
인접 threshold에서도 성과가 유지되는 signal을 선호.
```

### 5.3 지표별 수익률 검증 방식

지표 산출 후 바로 ML로 가지 않는다. 먼저 56개 signal 각각을 단독 전략으로 돌려 수익률을 확인한다.

Step 10 단독 검증:

| 항목 | 기준 |
|---|---|
| 평가 시작 | `2010-01-01` |
| 수익률 | 주별 수익률, 수요일 close-to-close |
| Benchmark | S&P 500 주별 수익률 |
| 보유기간 | 최대 4주 |
| 비용 | 편도 10bp |
| Threshold grid | 2.1, 2.2, ..., 3.0 |
| Entry | `signal > +threshold` 또는 `signal < -threshold` |
| 성과 기준 | benchmark 대비 active excess return |

검증 순서:

```text
1. 56개 signal 산출
2. 각 signal별 threshold 2.1~3.0 반복
3. threshold별 단독 rule-based 수익률 계산
4. net excess return, drawdown, trade count, stability 확인
5. 안정적인 signal 후보 선택
```

여기서 말하는 기간 구분:

| 구분 | 구현된 기간 | 쓰이는 위치 |
|---|---|---|
| Signal 산출 기간 | `RoC 1/5/10/21일`, `Streak 3/5/7일` | Step 10 feature 계산 |
| 단독 signal 검증 | 최대 4주 보유 | Step 10 threshold grid |

### 5.4 최종 선택 Feature 2개

단독 검증 결과를 바탕으로 최종 전략 후보 feature는 아래 2개로 압축했다.

| 선택 순위 | Feature | Best threshold | 역할 |
|---:|---|---:|---|
| 1 | `PCR_resid_VW` | 2.5 | 거래량 가중 SKEW 기준으로 제거한 PCR 잔차 |
| 2 | `PCR_resid_base` | 2.9 | 논문 방식 SKEW 기준으로 제거한 PCR 잔차 |

단독 검증 결과:

| Feature | Best threshold | Net excess ann. | Gross excess ann. | Hit rate | Trades | Stability |
|---|---:|---:|---:|---:|---:|---|
| `PCR_resid_VW` | 2.5 | 7.32% | 10.02% | 52.99% | 16,688 | 9 positive / std 0.0339 |
| `PCR_resid_base` | 2.9 | 4.35% | 7.04% | 50.89% | 13,151 | 8 positive / std 0.0225 |

연도별 단독 검증 결과, 10bp 비용 차감 후 net 및 leg 분해:

```text
Net = Short-only leg + Long-short leg - Cost

Short-only leg:
  long 후보가 없을 때 benchmark - short basket

Long-short leg:
  long 후보가 있을 때 long basket - short basket
```

`PCR_resid_VW`, threshold 2.5:

| Year | Net | Short-only leg | Long-short leg | Cost |
|---:|---:|---:|---:|---:|
| 2013 | -5.77% | 0.00% | -2.77% | 3.00% |
| 2014 | -6.56% | 5.98% | -9.83% | 2.70% |
| 2015 | 5.31% | -1.24% | 9.18% | 2.64% |
| 2016 | 6.31% | 2.65% | 6.29% | 2.63% |
| 2017 | 3.36% | 3.20% | 2.79% | 2.64% |
| 2018 | 1.66% | -1.31% | 5.62% | 2.66% |
| 2019 | 7.27% | -0.18% | 10.04% | 2.59% |
| 2020 | 25.54% | 0.00% | 28.21% | 2.68% |
| 2021 | -11.98% | 1.12% | -10.36% | 2.74% |
| 2022 | 2.88% | 4.38% | 1.13% | 2.62% |
| 2023 | -0.73% | 0.00% | 1.84% | 2.57% |
| 2024 | 59.87% | -0.23% | 62.75% | 2.65% |

`PCR_resid_base`, threshold 2.9:

| Year | Net | Short-only leg | Long-short leg | Cost |
|---:|---:|---:|---:|---:|
| 2013 | 3.62% | -0.01% | 6.58% | 2.96% |
| 2014 | -15.96% | 4.50% | -17.78% | 2.68% |
| 2015 | -3.18% | 0.24% | -0.81% | 2.62% |
| 2016 | -0.66% | 1.58% | 0.38% | 2.62% |
| 2017 | -0.99% | -1.74% | 3.35% | 2.61% |
| 2018 | 7.04% | 1.92% | 7.78% | 2.66% |
| 2019 | 23.81% | 0.13% | 26.25% | 2.56% |
| 2020 | 5.09% | 1.48% | 6.30% | 2.69% |
| 2021 | -6.02% | 0.62% | -3.91% | 2.73% |
| 2022 | 11.16% | -3.33% | 17.10% | 2.60% |
| 2023 | 6.49% | 0.27% | 8.77% | 2.55% |
| 2024 | 21.43% | 9.46% | 14.61% | 2.64% |

2024년 성과 해석:

| Feature | 2024 Net | 주된 원인 |
|---|---:|---|
| `PCR_resid_VW` | 59.87% | Long-short leg +62.75%. 2024년 8~10월, 신호상 매수 대상 종목들이 매도 대상 종목들보다 크게 상승 |
| `PCR_resid_base` | 21.43% | Short-only leg +9.46%, Long-short leg +14.61%. 매도 대상 종목의 부진과 매수 대상 종목의 강세가 모두 기여 |

연도별 성과가 갈리는 상황:

| 상황 | 결과 | 대표 연도 | 해석 |
|---|---|---|---|
| Long-short leg 강한 양(+) | 수익률 높음 | 2019, 2020, 2024 | 매수 대상 종목 수익률이 매도 대상 종목 수익률보다 크게 높음 |
| Short-only leg도 양(+) | 수익률 보강 | 2022, 2024 base | 매수 대상이 거의 없을 때, 매도 대상 종목이 시장보다 부진 |
| Long-short leg 음(-) | 수익률 낮음 | 2014, 2021 | 신호가 반대로 작동. 매수 대상이 매도 대상보다 부진 |
| Long-short leg가 작고 비용은 일정 | 수익률 보합/약세 | 2016 base, 2023 VW | alpha가 작으면 연간 약 2.5~3.0% 비용 drag가 성과를 잠식 |

핵심 코멘트:

```text
높은 수익률:
  시장 전체가 올랐는지 내렸는지보다,
  "매수로 잡은 종목"이 "매도로 잡은 종목"보다 얼마나 더 좋았는지가 중요.
  이 차이가 크게 벌어진 해에 성과가 집중.

낮은 수익률:
  매수 대상이 오히려 매도 대상보다 부진하거나,
  둘의 차이가 작아서 비용을 넘지 못하는 해에 발생.

2024년:
  단순히 시장이 좋았기 때문이라기보다,
  PCR_resid_VW 기준으로 매수 대상 종목이 매도 대상 종목보다 매우 강했던 해.
```

최종 feature 해석:

```text
PCR_resid_VW:
  거래량 가중 SKEW를 기준으로 PCR의 공통 성분 제거.
  실제 거래량이 실린 옵션 가격 정보 대비 추가 put 수요를 포착.

PCR_resid_base:
  논문 방식 SKEW를 기준으로 PCR의 공통 성분 제거.
  원 논문 정의와 직접 연결되는 보수적 보조축.

두 feature를 같이 쓰는 이유:
  VW 방식 = 실제 거래 집중도를 반영
  base 방식 = 논문 정의와 일관성 유지
  둘 다 PCR residual이므로 경제적 의미는 같지만 측정 방식이 다름
```

---

## 6. Composite Score 생성 로직

### 6.1 Threshold-aware Feature Engineering

선택된 2개 signal을 raw value 그대로 쓰지 않는다. 각 signal의 best threshold를 반영해 ML 입력으로 바꾼다.

각 selected signal `x`, best threshold `b`에서 3개 feature를 만든다.

```text
scaled          = x / b
signed_extreme  = +1 if x > b, -1 if x < -b, else 0
abs_excess      = max(abs(x) - b, 0)
```

각 transform의 의미:

| Transform | 의미 |
|---|---|
| `scaled` | threshold 대비 signal이 얼마나 큰지 |
| `signed_extreme` | 임계값을 넘은 극단 신호인지 |
| `abs_excess` | 임계값을 초과한 강도의 크기 |

최종 ML 입력 수:

```text
2 selected signals × 3 threshold-aware transforms = 6 inputs
```

실제 ML input:

| 원천 signal | ML transform |
|---|---|
| `PCR_resid_VW` | `scaled`, `signed_extreme`, `abs_excess` |
| `PCR_resid_base` | `scaled`, `signed_extreme`, `abs_excess` |

이 구조의 목적:

```text
raw signal의 절대 크기만 사용하지 않음.
각 signal에서 검증된 threshold를 feature 자체에 반영.
Ridge는 6개 threshold-aware input을 조합해 composite bearish score 생성.
```

### 6.2 Walk-forward Ridge

| 항목 | 값 |
|---|---|
| 모델 | RidgeCV |
| 훈련창 | 1260 거래일 |
| 재학습 | 21 거래일마다 |
| 예측 대상 | 향후 5거래일 return |
| Embargo | 5 거래일 |
| Score 표준화 | 종목별 rolling 252d z-score |
| 최종 파일 | `composite_score_selected_weighted_tw1260.parquet` |

학습/예측 흐름:

```text
1. t일까지의 과거 1260 거래일 사용
2. 향후 5거래일 return을 target으로 학습
3. hold_days=5 만큼 embargo 적용
4. 21거래일마다 Ridge 재학습
5. 매일 각 종목의 raw bearish score 생성
6. 종목별 rolling 252d z-score로 표준화
7. 최종 composite_score 산출
```

Score 방향:

```text
score가 높을수록 bearish
score > threshold → underweight 후보
```

주의:

```text
이 score는 절대수익률 예측값이 아니라,
"이 종목을 S&P 500 대비 덜 보유해야 하는 bearish 강도"로 해석한다.
```

---

## 7. 최종 포트폴리오 로직

최종 채택:

```text
threshold      = 2.5
strategy       = bearish-only
max_hold_days  = 21
eval_start     = 2015-01-01
cost           = 10bp per side
```

### 7.1 Universe

| 항목 | 기준 |
|---|---|
| Benchmark | S&P 500 |
| 구성종목 | point-in-time membership |
| Weight | CRSP 시가총액 기반 일별 weight |
| 옵션 데이터 없는 종목 | 제외하지 않고 index weight 유지 |

핵심:

```text
기본 포지션은 S&P 500 그대로 보유.
active overlay는 일부 종목의 비중만 조정.
옵션 데이터가 없다고 종목을 빼지 않음.
```

### 7.2 Entry

점수 해석:

```text
score가 높다  = bearish signal 강함
score가 낮다  = bullish signal 강함

최종 threshold = ±2.5
```

후보 종목 분류:

```text
score(i,t) > +2.5:
  하락/부진 가능성이 큰 종목
  → S&P 500 기준 비중보다 적게 보유
  → underweight 후보

score(i,t) < -2.5:
  반대 방향으로 강한 종목
  → S&P 500 기준 비중보다 더 많이 보유할 수 있음
  → overweight 후보
```

Two-sided 기본 매매 로직:

```text
1. 전일 score 확인

2. score > +2.5 종목을 underweight
   - 기존 S&P 500 비중에서 일부를 줄임
   - 종목별 최대 active 조정폭은 2%p
   - index weight가 2%보다 작으면 최대 0%까지 축소

3. 줄인 비중을 proceeds_pool로 모음
   - 예: A, B, C를 underweight해서 총 1.5%p 비중이 생김

4. score < -2.5 종목이 있으면 그 종목들에 overweight
   - proceeds_pool을 long 후보에 배분
   - 각 종목 overweight도 최대 2%p

5. long 후보가 부족하거나 cap 때문에 돈이 남으면
   - 남은 비중은 신호 없는 S&P 500 종목에 index weight 비례로 배분
   - 현금 보유 아님
   - 전체 포트폴리오는 계속 거의 100% 투자 상태
```

간단 예시:

```text
S&P 500 기본 비중:
  A = 1.0%
  B = 0.8%
  C = 0.7%
  D = 1.5%
  기타 = 96.0%

전일 score:
  A = +3.0  → +2.5 초과 → underweight
  B = +2.7  → +2.5 초과 → underweight
  C = -2.8  → -2.5 미만 → overweight 후보
  D = -3.1  → -2.5 미만 → overweight 후보

매매:
  A 비중 축소: 1.0% → 0.0%  proceeds +1.0%p
  B 비중 축소: 0.8% → 0.0%  proceeds +0.8%p
  proceeds_pool = 1.8%p

  C overweight: 0.7% → 1.6%
  D overweight: 1.5% → 2.4%

결과:
  나쁘게 나온 종목 A/B는 덜 들고,
  좋게 나온 종목 C/D는 더 들음.
  총 투자금은 S&P 500과 거의 동일하게 유지.
```

최종 채택한 bearish-only 설정:

```text
최종 전략:
  score > +2.5 종목만 underweight

  score < -2.5 종목을 별도 alpha long으로 직접 overweight하지 않음
  underweight로 생긴 비중은 신호 없는 S&P 500 종목에 비례 배분
```

채택 이유:

```text
two-sided로 long 후보까지 적극 overweight할 수도 있지만,
최종 선택은 high bearish score 종목을 피하는 쪽.
수익률은 약간 낮아질 수 있으나 IR, drawdown, turnover가 더 안정적.
```

### 7.3 Position Constraints

| 제약 | 구현 |
|---|---|
| 공매도 | 없음 |
| 레버리지 | 없음 |
| 종목별 active cap | 2% |
| 소형주 | 최대 0%까지 축소 |
| 대형주 | index weight에서 최대 2%p 축소 |
| 매도 대금 | 비-tilted 종목에 index weight 비례 재배분 |
| active weight 합 | 매일 0에 가깝게 유지 |

예시:

```text
종목 A index weight = 0.50%
score(A) = 3.1
→ A를 0.50% 전부 축소
→ A 최종 보유비중 = 0%

종목 B index weight = 5.00%
score(B) = 3.0
→ B를 2.00%p 축소
→ B 최종 보유비중 = 3.00%
```

매도 대금 처리:

```text
underweight로 생긴 현금은 cash로 보유하지 않음.
시그널 없는 S&P 500 종목들에 index weight 비례로 재분배.
결과적으로 net long, beta 약 1 유지.
```

### 7.4 Exit

| Exit | 기준 |
|---|---|
| Time exit | 21 거래일 보유 후 복구 |
| Signal exit | score가 exit threshold 이하로 약화되면 복구 |
| Risk override | VIX extreme 구간에서 신규 tilt 제한/해제 |

보유기간 해석:

```text
논문 아이디어는 1주 alpha에서 출발.
최종 포트폴리오 실험에서는 turnover/drawdown 안정성을 감안해 21거래일 hold 채택.
즉, signal은 단기 정보 기반이지만 포트폴리오 운용은 더 완만하게 적용.
```

### 7.5 Daily PnL

성과는 benchmark 수익률을 다시 빼서 계산하지 않는다.

```text
active_return_t = Σ active_weight_i,t × stock_return_i,t
portfolio_return_t = sp500_return_t + active_return_t
```

거래비용:

```text
진입/복구 편도 거래비용 = 10bp 기준
보고 기준 = 0bp, 5bp, 10bp, 20bp 모두 산출
최종 판단 = 10bp
```

### 7.6 Long leg 포함 전략과 최종 전략 비교

5.4의 단독 feature 검증에서는 long-short leg 성과가 좋게 나온다.
따라서 자연스러운 다음 질문은 아래와 같다.

```text
score > +2.5 종목을 underweight하고,
score < -2.5 종목을 overweight하면 더 좋은가?
```

이 방식은 `two-sided overlay`다.

```text
Two-sided:
  score > +2.5  → underweight
  score < -2.5  → overweight

Bearish-only:
  score > +2.5  → underweight
  score < -2.5  → 직접 overweight하지 않음
  남는 비중은 신호 없는 S&P 500 종목에 비례 배분
```

동일 threshold 2.5, 10bp 기준 비교:

| 전략 | Long leg 사용 | Net excess ann. | IR | Max active DD | Annual turnover | Entry trades |
|---|---|---:|---:|---:|---:|---:|
| Two-sided overlay | O | 0.10% | 0.35 | -7.14% | 2.32 | 17,828 |
| Bearish-only final | X | 0.47% | 0.66 | -3.08% | 0.96 | 4,897 |

해석:

```text
단독 signal 검증:
  long-short 구조가 좋아 보임.
  특히 PCR residual 단독으로 보면 low signal 종목의 long leg도 alpha가 있음.

최종 portfolio 검증:
  ML composite score, 일별 운용, 21일 보유, 2% cap, 거래비용을 모두 반영.
  long leg까지 켜면 거래 수와 turnover가 크게 증가.
  drawdown도 커지고 IR이 낮아짐.

결론:
  long leg가 완전히 쓸모없다는 뜻은 아님.
  다만 최종 운용 조건에서는
  "좋아 보이는 종목을 더 사는 것"보다
  "나빠 보이는 종목을 덜 들고 피하는 것"이 더 안정적.
```

최종 선택:

```text
성과 수준: bearish-only 우위
위험 조정 성과: bearish-only 우위
drawdown: bearish-only 우위
turnover/거래비용 부담: bearish-only 우위

→ 최종 포트폴리오 로직은 bearish-only 채택
```

---

## 8. 전체 실행 파이프라인 요약

```text
Step 09
  daily SKEW 4종 생성
  - SKEW_base
  - SKEW_VW
  - VS_base
  - VS_VW

Step 10
  56개 signal 생성
  signal별 2.1~3.0 threshold grid 단독 검증
  selected feature 후보 저장

Step 11
  selected feature 중 top_k=2 사용
  PCR_resid_VW, PCR_resid_base 선택
  threshold-aware 6개 ML input 생성
  walk-forward Ridge로 composite score 생성

Step 12
  composite score > 2.5 종목 underweight
  S&P 500 bearish-only overlay 백테스트

Step 12.5 / 12.6
  threshold 비교표 및 차트 생성

Step 13
  최종 성과 리포트 생성
```

---

## 9. 왜 2.5 Threshold인가

2.4 vs 2.5 비교:

| 항목 | 2.4 | 2.5 | 판단 |
|---|---:|---:|---|
| Net excess ann., 10bp | 0.486% | 0.474% | 2.4 근소 우위 |
| IR | 0.595 | 0.662 | 2.5 우위 |
| Tracking error | 1.28% | 1.11% | 2.5 우위 |
| Max active drawdown | -4.46% | -3.08% | 2.5 우위 |
| Annual turnover | 1.09 | 0.96 | 2.5 우위 |
| Entry trades | 5,572 | 4,897 | 2.5 우위 |

결론:

```text
2.4 = 수익률만 아주 근소하게 높음
2.5 = IR, drawdown, turnover, trade count에서 더 안정적
→ 최종 threshold는 2.5
```

---

## 10. 최종 성과

최종 산출물:

```text
final_tw1260_bearish_hold21
```

평가 기준:

```text
2015-01-01 이후
threshold = 2.5
10bp per side
bearish-only
max_hold_days = 21
```

| 항목 | 값 |
|---|---:|
| Gross excess return, annualized | 0.73% |
| Net excess return, annualized | 0.47% |
| Information ratio | 0.66 |
| Tracking error, annualized | 1.11% |
| Max active drawdown | -3.08% |
| Annual 1-way turnover | 0.96 |
| Entry trades | 4,897 |
| Evaluation days | 2,445 |
| Net active cumulative return | 4.60% |
| BM cumulative return | 499.54% |
| BM + net overlay cumulative return | 527.74% |

성과 해석:

```text
목표는 절대수익 극대화가 아니라
S&P 500 대비 낮은 tracking error의 초과수익.

전략은 시장 방향성 베팅이 아니라
index 내부의 high-downside-risk 종목 회피 overlay.
```

---

## 11. 성과 차트

2.5 threshold 기준 BM 대비 누적성과:

![final_tw1260_bearish_hold21_th_2_5](S:/파트타이머/@@개발_파트타이머/최우영/Request/IVT/data/result/phase3/backtest/charts/final_tw1260_bearish_hold21_th_2_5.png)

차트 파일:

```text
S:\파트타이머\@@개발_파트타이머\최우영\Request\IVT\data\result\phase3\backtest\charts\final_tw1260_bearish_hold21_th_2_5.png
```

차트 요약 CSV:

```text
S:\파트타이머\@@개발_파트타이머\최우영\Request\IVT\data\result\phase3\backtest\charts\final_tw1260_bearish_hold21_summary.csv
```

발표 패키지(`IVT_vSent`)에 같이 포함한 근거 파일:

| 파일 | 발표 시 용도 |
|---|---|
| `Summary.md` | 전략 논리, feature 생성, ML score, portfolio rule, 최종 성과를 설명하는 메인 문서 |
| `README.md` | 동일 결과를 다시 생성하는 실행 순서와 명령어 근거 |
| `final_tw1260_bearish_hold21_th_2_5.png` | 2.5 threshold 기준 BM 대비 누적성과 차트 |
| `final_tw1260_bearish_hold21_summary.csv` | 차트에 사용된 누적성과 요약 수치 |
| `final_tw1260_bearish_hold21_comparison_summary.csv` | 2.4 vs 2.5 threshold 비교 및 2.5 선택 근거 |
| `final_tw1260_bearish_hold21_full_period_performance.csv` | 최종 전략의 전체 기간 성과 지표 원천 |
| `final_tw1260_bearish_hold21_yearly_report.csv` | 연도별 성과 및 특정 연도 강약 확인 |
| `final_tw1260_bearish_hold21_yearly_report_pivot.csv` | 연도별 성과를 발표 중 빠르게 확인하기 위한 피벗 요약 |
| `selected_features.csv` | 최종 선택된 signal 2개 확인 |
| `threshold_grid_all_signals.csv` | 전체 후보 signal의 threshold별 검증 결과 |
| `selected_two_features_yearly_leg_decomp.csv` | 선택된 2개 signal의 연도별 long/short leg 기여도 |
| `selected_two_features_weekly_leg_decomp.csv` | 선택된 2개 signal의 주간 단위 leg 분해 상세 |
| `composite_score_selected_weighted_tw1260.parquet` | RidgeCV로 생성한 최종 composite score 원본 |