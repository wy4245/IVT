# IVT

## 2.5 Threshold 기준 최종 전략 실행 순서

아래 명령은 프로젝트 루트(`C:\Users\USER\Desktop\IVT`)에서 PowerShell로 실행한다.
기본 데이터/결과 경로는 `configs/paths.py`에 정의된 `S:\파트타이머\@@개발_파트타이머\최우영\Request\IVT`이다.

### 0. 환경 준비

```powershell
cd C:\Users\USER\Desktop\IVT
uv sync
```

기본 `S:` 경로가 아닌 다른 저장소를 쓰려면 실행 전에 아래 환경변수를 지정한다.

```powershell
$env:IVT_DATA_DIR="D:\IVT\data"
$env:IVT_RAW_DIR="D:\IVT\raw"
$env:IVT_CACHE_DIR="D:\IVT\data\raw"
$env:IVT_OUTPUT_DIR="D:\IVT\data\result"
```

### 1. 원천 데이터 수집

WRDS 원천 데이터부터 다시 받을 때만 실행한다. 이미 `raw/`, `data/raw/` 캐시가 있으면 이 단계는 생략 가능하다.

```powershell
uv run python scripts/data_fetch.py --start-year 1996 --end-year 2024 --username YOUR_WRDS_USERNAME
```

캐시 검증만 할 때:

```powershell
uv run python scripts/data_fetch.py --start-year 1996 --end-year 2024 --only validate
```

### 2. Daily SKEW 4종 생성

```powershell
uv run python scripts/step09_build_daily_skew.py --start 1996 --end 2024
```

### 3. 56개 시그널 및 threshold grid 생성

```powershell
uv run python scripts/step10_compute_signals.py --start 1996 --end 2024 --eval-start 2010-01-01 --selection-top-k 15
```

주요 산출물:

```text
data/raw/signals/all_signals.parquet
data/result/phase3/signal_validation/threshold_grid_all_signals.csv
data/result/phase3/signal_validation/selected_features.csv
```

### 4. 최종 ML score 생성

최종 기준은 selected-weighted feature, 1260 거래일 학습창, ridge 가중 모델이다.

```powershell
uv run python scripts/step11_train_ml_model.py --start 1996 --end 2024 --feature-mode selected-weighted --train-window 1260 --refit-freq 21 --hold-days 5 --score-z-window 252 --top-k 10 --weighted-model ridge --output-name composite_score_selected_weighted_tw1260
```

주요 산출물:

```text
data/raw/signals/composite_score_selected_weighted_tw1260.parquet
```

### 5. 2.5 threshold 최종 백테스트 실행

2.5만 바로 실행해서 기본 `daily_returns.parquet`, `performance.parquet`, `trades.parquet`를 갱신한다.

```powershell
uv run python scripts/step12_enhanced_index_backtest.py --start 1996 --end 2024 --score-file composite_score_selected_weighted_tw1260.parquet --abs-hi 2.5 --abs-lo -2.5 --max-hold-days 21 --bearish-only --eval-start 2015-01-01
```

### 6. 2.4 vs 2.5 비교표 재생성

2.5 선택 근거를 다시 확인하려면 2.4와 2.5 grid를 저장한 뒤 연도별 리포트를 만든다.

```powershell
uv run python scripts/step12_enhanced_index_backtest.py --start 1996 --end 2024 --score-file composite_score_selected_weighted_tw1260.parquet --threshold-grid --grid-start 2.4 --grid-end 2.5 --grid-step 0.1 --max-hold-days 21 --bearish-only --eval-start 2015-01-01 --run-label final_tw1260_bearish_hold21
```

```powershell
uv run python scripts/step12_5_backtest_report.py --thresholds 2.4 2.5 --grid-dir "S:\파트타이머\@@개발_파트타이머\최우영\Request\IVT\data\result\phase3\backtest\threshold_grid_final_tw1260_bearish_hold21" --output-prefix final_tw1260_bearish_hold21_
```

2.5 기준 BM 대비 누적성과 차트:

```powershell
uv run python scripts/step12_6_plot_benchmark_excess.py --thresholds 2.5 --grid-dir "S:\파트타이머\@@개발_파트타이머\최우영\Request\IVT\data\result\phase3\backtest\threshold_grid_final_tw1260_bearish_hold21" --cost-bps 10 --output-prefix final_tw1260_bearish_hold21
```

### 7. 최종 성과 리포트 생성

5단계의 2.5 단일 백테스트 결과를 기준으로 상세 리포트를 만든다.

```powershell
uv run python scripts/step13_performance_report.py
```

주요 결과 파일:

```text
data/result/phase3/backtest/performance.parquet
data/result/phase3/backtest/final_tw1260_bearish_hold21_comparison_summary.csv
data/result/phase3/backtest/final_tw1260_bearish_hold21_full_period_performance.csv
data/result/phase3/backtest/final_tw1260_bearish_hold21_yearly_report.csv
data/result/phase3/backtest/charts/final_tw1260_bearish_hold21_summary.csv
data/result/phase3/report/performance_summary.csv
```

### 현재 채택 기준

현재 최종 비교 결과에서는 2.4가 10bp 비용 후 연환산 net에서 아주 근소하게 높지만, 차이가 작고 2.5가 IR, drawdown, turnover, 연도별 안정성에서 우세하다. 따라서 실전 채택 기준은 `threshold=2.5`, `bearish-only`, `max_hold_days=21`, `eval_start=2015-01-01`이다.
