# EconAnalysis research extension — 18 December 2026

The v1.0.0 baseline is retained. This extension is a separately evaluated research layer; it does not replace the benchmark champion. Original Python source is MIT-licensed. Underlying datasets and externally authored content remain subject to source terms, and no third-party rights are granted.

## Reproduction
Run from the repository root, after installing requirements.txt:
```bash
python monitoring/audit.py --root .
python monitoring/unimelb_model.py --root . --workbooks /path/to/extracted/workbooks
python monitoring/recent_model.py --root .
python monitoring/monitor.py --root .
python monitoring/collect_macro.py
python monitoring/score_annual.py
```

The University of Melbourne raw workbooks are intentionally excluded pending confirmation of redistribution terms. Obtain them from https://fbe.unimelb.edu.au/economics/macrocentre/artmdatabase. The inventory records checksums, selected vintage coverage and source sheet. The CPI series ends at 2016Q2 and GDP at 2017Q1, while labour and monetary aggregates end April 2017. Period-end availability is conservatively applied to vintage columns. The original observation dates and vintages are distinct. Industrial and manufacturing production indices are output indicators. Fiscal spreadsheets are inventoried separately and require explicit budget/MYEFO/FBO release-dating, classification and scale harmonisation before model inclusion.

The matched historical comparison contains 262 decisions (1993–September 2016), 151 evaluation decisions (2003–2016), and 18 evaluated cuts. Policy-only log loss .6582 versus .7222 for real-time core and .8215 for expanded. The later 2010–2016 subset favours frequency (.6796). No conclusion of causality or full 1993–2026 real-time coverage. The modern archive has 55/83 labour releases and 115/163 other release editions, with schema failures listed separately. Missing vintage observations are not silently replaced with latest data. The modern model is exploratory, sparse and not used to change current forecasts.

## Prospective monitoring
Each daily policy-only forecast is recorded with issue timestamp, official source checksum and stable model version. The calibration is frozen to historical out-of-sample cut probabilities; hike and hold receive proportional remaining mass. New policy outcomes are incorporated as they become known, with continuity checks. Scores use the latest eligible pre-announcement forecast per decision. Archive releases are separate monitoring inputs, and their inclusion cannot alter the live model without an explicit version and backtest. Bank forecasts are frozen as dated point estimates rather than probabilities. Annual scoring occurs after 2027 ends; the eight-meeting frequency is an approximate 2027 calendar baseline.

## Outstanding coverage
2016Q3–2019 CPI, 2017–2019 GDP, labour and money, quarterly CPI before monthly series, older wages and credit, household balance sheets and arrears, ASIC corporate insolvencies, exchange rate and market stress, fiscal publication vintages. The current archive collectors have transparent errors. ABS and RBA series credited to respective sources; no endorsement. A clean-room external assessment has not been commissioned.

The recent sensitivity has only eight scored decisions, none cuts, after applying the matched sample and requiring all three decision classes in training. It is statistically inadequate for choosing a new model. The workbook manifest inventories all 62 supplied workbooks. No raw workbook or value-level wholesale vintage matrix is distributed.
