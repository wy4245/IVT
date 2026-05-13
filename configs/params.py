# 논문 Appendix 필터 임계값
IV_MIN, IV_MAX = 0.03, 2.00
MID_PRICE_MIN = 0.125
DTM_MIN, DTM_MAX = 10, 60
MONEYNESS_LO, MONEYNESS_HI = 0.78, 1.07

# OTM put / ATM call moneyness 범위 (open interval, 경계값 제외)
OTM_PUT_LO, OTM_PUT_HI = 0.80, 0.95
ATM_CALL_LO, ATM_CALL_HI = 0.95, 1.05

PRICE_MIN = 5.0                # 주가 $5 필터
WEEKLY_SKEW_MIN_OBS = 2        # 주별 SKEW 최소 관측일 (논문 명시, 변경 금지)
N_QUINTILES = 5

# Newey-West 래그
NW_LAG_DEFAULT = 0             # 논문 기본: i.i.d.
NW_LAG_ROBUSTNESS = 4          # 주별 데이터 robustness
# Step 6 지속성 분석: 보유기간 겹침(overlapping) → NW lag = 보유기간 - 1
