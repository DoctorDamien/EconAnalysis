# Australian monetary policy reaction function, 1993–2026
Independent research prototype. Cut-off 18 December 2026. Source: RBA 2026 (historical data from 1990–2026). No central bank endorsement.

## Reproduce
Python 3.11+ (tested with the versions in requirements.txt, use a compatible Python version for these wheels).

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python model.py --replay
    python horizons.py
    python diagnostics.py

Frozen derived input panels included. For rebuilding from official source files instead:

    python download.py
    python model.py
    python horizons.py
    python diagnostics.py

The source files themselves are not redistributed. The download may retrieve subsequently revised/extended archival workbooks; compare SHA-256 to results/metadata.json, and do not overwrite the frozen original results if the aim is exact replication. Work on a copy. The recent observed-vintage supplement is hand-transcribed in model.py and fixed as at 18 December 2026; extending the cut-off requires updating the supplement, and the recent source mapping.

## Data and provenance
* Decision history (effective dates, actual changes plus no-change meetings): https://www.rba.gov.au/statistics/cash-rate/
* Archived RBA staff forecasts: https://www.rba.gov.au/statistics/historical-forecasts.html
* Forecasts data sheets (not retrospective Actuals / Errors) from https://www.rba.gov.au/statistics/xls/underlying-inflation-by-horizon.xls , https://www.rba.gov.au/statistics/xls/gdp-by-horizon.xls , https://www.rba.gov.au/statistics/xls/unemployment-rate-by-horizon.xls .
* Recent regular Statement on Monetary Policy forecast vintages: https://www.rba.gov.au/statistics/xls/smp-forecast-archive.xlsx . Supplementary lagged observations for May 2025–November 2026 are sourced from contemporaneous SMP/ABS releases and recorded in model.py.
* RBA archival notes: https://www.rba.gov.au/publications/rdp/2012/2012-07/appendix-b.html
* RBA historical timing analysis: https://www.rba.gov.au/publications/rdp/2017/2017-02/appendix-c.html
* RBA copyright/disclaimer: https://www.rba.gov.au/copyright/ . Source: Reserve Bank of Australia 2026; some underlying observations originated with ABS; RBA does not endorse this analysis.

## Design
The 369 actual rate decisions include holds, hikes, cuts and out-of-cycle decisions. Prior rate continuity checked. No fake holds in non-meeting months. Monthly panel 408 dates; Dec 2026 is partial. Meeting features constructed on day before each effective date; no same-month forecast is used until the end of the forecast month. Historical source forecasts were available internally at the time; most are published publicly with a lag. This is a retrospective proxy for the RBA's internal information set, not a historically implementable public-data trading strategy.
Three historical archive series joined by quarter using the latest of their individual vintage months. For March/September vintages target next quarter, June/December target two quarters ahead. Annual GDP growth compounded from four quarterly values in same forecast vintage. No target substitutions required. Underlying inflation definitions differ over history. Forecast changes across vintages can include horizon changes. Current vintage Nov 2026; June 2027 forecasts inflation 3.5%, GDP 1.6%, unemployment 4.8%. The observed-only sensitivity uses t-2 lagged observations embedded in forecast vintage files, not a complete first-release ABS database, with missing values imputed on training folds. No bank economist forecasts or market pricing are direct features, but RBA forecasts can embed cash-rate market assumptions.

## Methods
Multinomial logistic regression with standardisation, train-only median imputation and L2 regularisation (C=.25); policy-only, core forecasts, expanded macro forecasts with changes, and lagged observations; random forest (depth 4, 300 trees, min leaf 12), ordinal binary threshold models (C=.1) for cut counts, and expanding empirical frequencies (Laplace smoothing). Compare expanding and rolling 10-year versions for core and macro. Fixed candidate specifications; no hyperparameter optimisation. Walk forward annual fits beginning 2003; 1993–2002 warm-up, development evaluation 2003–2018, later evaluation 2019–2026. Expanding test-year refits include only prior years. Long-horizon training labels must mature before test-year start. Every actual decision after warm-up has an OOS probability. Calendar and meeting windows overlap: effective sample size is less than the row count. Binary calibration trained on 2003–2018 OOS probabilities and evaluated on 2019–2026, refitted to all OOS probabilities for current estimate. 500 circular three-year moving-block training resamples give an indicative parameter sensitivity interval, not an event-confidence interval. Wilson intervals for calendar-year fractions assume independent years, which is only approximate.

## Main results
Selected next-decision policy-only multinomial model: 2.04% cut, 24.06% hike, 73.90% hold (raw). Calibrated cut estimate 3.56%; diagnostic holdout cut Brier falls from .09738 to .09567. All-model next decision conditional cut range 2.04–5.65%. Rate cuts are uncommon and argmax class recall is low (2/27), despite overall accuracy 77.34%. Always hold gets 75.78%. Full annual model comparison favours unconditional frequency by development log loss; for next eight meetings unconditional P(2–4 cuts)=26.80%; conditional models 13.42–19.50% approximately, with weaker historical cut-count forecasting. Treat conditional annual probabilities as exploratory, not validated precise predictions. For full 12 months frequencies P(2–4)=29.93%. Calendar years (1993–2026) 13/34 had 2–4 cuts. These historical benchmarks have different horizons and denominators.
No claim of causal estimates, comprehensive macro/micro coverage, or externally validated predictions. Important omitted variables include hours worked, vacancies, underemployment, financial stress and credit spreads, wage growth, household debt and household spending, fiscal and external shocks, exchange rates and policy regime. The forecast-vintage framework can be expanded when date-stamped, release-accurate historical observed data are obtainable. The separate University of Melbourne real-time ABS dataset could not be downloaded in this run.

## Outputs
* forecast_vintages.csv, decision_panel.csv, monthly_panel.csv, current_features.csv: frozen derived input datasets.
* meeting_oos.csv, annual_oos.csv, schedule_oos.csv: predictions generated strictly from earlier outcomes, by model, test origin and probability class.
* meeting_metrics.csv, annual_metrics.csv, schedule_metrics.csv: out-of-sample accuracy, log loss, Brier and AUC; schedule metrics use logloss spelling.
* forecast.csv: current next-decision and 12-month probabilities; class 5 means five or more.
* schedule_forecast.csv: next 2, 4, 6, 8 decisions; columns in excess of horizon blank.
* calendar_year_counts.csv, calendar_frequency_intervals.csv: non-overlapping empirical counts and intervals.
* meeting_calibration.csv, annual_calibration.csv: probability bin calibration.
* two_to_four_metrics.csv: direct evaluation of the two-to-four cut event.
* calibration_diagnostic.csv, calibration_holdout.csv, block_bootstrap.csv, block_bootstrap_quantiles.csv: calibration and sensitivity.
* coefficients.csv: standardised fitted multinomial coefficients, relative to other classes (not causal effects).
* metadata.json, selection.json: input checksums, summary and model-selection provenance.
