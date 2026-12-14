# DrugEx Run Health Report

Generated: `2026-12-14 12:38:31` · Root: `/home/kolar/DrugEx/_david/output` · Total runs: **317**

## Summary

| category | count | meaning |
|---|---:|---|
| `healthy` | 279 | model + complete TSVs + required figures + report.md |
| `no_model_saved` | 1 | missing `desired_ratio_at_stop.pkg` (needs diagnosis / re-run) |
| `no_eval_dataset` | 0 | model saved or training finished, missing/incomplete evaluation TSVs (rebuild) |
| `missing_figures_or_report` | 37 | datasets complete, missing/partial PNGs or `report.md` or late error |

## No Model Saved (Failed / Unfinished Training) (1)

| run | state | ep | figs | diagnosis |
|---|---|---:|---:|---|
| `20261206_0110_timing_scale_3ep_c16` | failed | 0 | 0/8 | stopped_in_setup_or_prior (epoch 0, 0.0h): 16 cores requested but worker pool failed to start. Run as `python -m _david.code.rl`, set DRUGEX_MP_CONTEXT=fork, or pass --set n_jobs=1. |

### Ready Remediation Commands

```bash
# 20261206_0110_timing_scale_3ep_c16: stopped_in_setup_or_prior (epoch 0, 0.0h): 16 cores requested but worker pool failed to start. Run as `python -m _david.code.rl`, set DRUGEX_MP_CONTEXT=fork, or pass --set n_jobs=1.
python -m _david.code.tools.metacentrum.submit submit --name timing_scale_3ep_c16 -- epochs=3 min_epochs=3 n_final=100
```

## No Evaluation Dataset (Model Saved, Needs Rebuild) (0)

_none_

## Missing or Partial Figures / Report (37)

| run | state | ep | figs | diagnosis |
|---|---|---:|---:|---|
| `20261114_0349_dp_m1e10q0` | complete | 70 | 9/8 | analysis failed in run.log |
| `20261114_0352_dw_m1e10q1` | complete | 42 | 9/8 | analysis failed in run.log |
| `20261114_0353_dp_m0e05q0` | complete | 70 | 9/8 | analysis failed in run.log |
| `20261114_0353_dp_m0e05q1` | complete | 59 | 9/8 | analysis failed in run.log |
| `20261114_0353_dp_m0e10q0` | complete | 63 | 9/8 | analysis failed in run.log |
| `20261114_0353_dp_m0e10q1` | complete | 70 | 9/8 | analysis failed in run.log |
| `20261114_0353_dp_m1e05q1` | complete | 65 | 9/8 | analysis failed in run.log |
| `20261114_0353_dw_m1e10q0` | complete | 42 | 9/8 | analysis failed in run.log |
| `20261114_0354_dp_m1e05q0` | complete | 70 | 9/8 | analysis failed in run.log |
| `20261114_0354_dw_m1e05q0` | complete | 59 | 9/8 | analysis failed in run.log |
| `20261114_0354_dw_m1e05q1` | complete | 61 | 9/8 | analysis failed in run.log |
| `20261114_0358_dw_m0e10q0` | complete | 66 | 9/8 | analysis failed in run.log |
| `20261114_0409_dw_m0e10q1` | complete | 70 | 9/8 | analysis failed in run.log |
| `20261114_0410_dw_m0e05q0` | complete | 48 | 9/8 | analysis failed in run.log |
| `20261114_0411_dw_m0e05q1` | complete | 70 | 9/8 | analysis failed in run.log |
| `20261116_0113_dp_m1e10q1` | complete | 70 | 9/8 | missing report.md; analysis failed in run.log |
| `20261116_0123_dp_m1e02r4c20q0` | complete | 70 | 9/8 | missing report.md; analysis failed in run.log |
| `20261116_0134_dp_m1e02r1c20q0` | complete | 70 | 9/8 | missing report.md; analysis failed in run.log |
| `20261116_0134_dp_m1e02r4c30q0` | complete | 70 | 9/8 | missing report.md; analysis failed in run.log |
| `20261116_0136_dp_m1e02r4c30q1` | complete | 70 | 9/8 | missing report.md; analysis failed in run.log |
| `20261116_0145_dp_m0e02r4c20q1` | complete | 70 | 9/8 | missing report.md; analysis failed in run.log |
| `20261116_0145_dp_m0e02r4c30q0` | complete | 70 | 9/8 | missing report.md; analysis failed in run.log |
| `20261116_0145_dp_m0e02r4c30q1` | complete | 70 | 9/8 | missing report.md; analysis failed in run.log |
| `20261116_0146_dp_m1e02r1c30q0` | complete | 70 | 9/8 | missing report.md; analysis failed in run.log |
| `20261116_0146_dp_m1e02r1c30q1` | complete | 70 | 9/8 | missing report.md; analysis failed in run.log |
| `20261116_0156_dp_m0e02r1c30q1` | complete | 55 | 9/8 | missing report.md; analysis failed in run.log |
| `20261116_0156_dw_m1e02r1c20q0` | complete | 70 | 9/8 | missing report.md; analysis failed in run.log |
| `20261116_0156_dw_m1e02r4c20q1` | complete | 70 | 9/8 | missing report.md; analysis failed in run.log |
| `20261116_0156_dw_m1e02r4c30q1` | complete | 70 | 9/8 | missing report.md; analysis failed in run.log |
| `20261116_0157_dw_m1e02r4c20q0` | complete | 70 | 9/8 | missing report.md; analysis failed in run.log |
| `20261116_0157_dw_m1e02r4c30q0` | complete | 70 | 9/8 | missing report.md; analysis failed in run.log |
| `20261116_0205_dw_m1e02r1c30q0` | complete | 70 | 9/8 | missing report.md; analysis failed in run.log |
| `20261116_0206_dw_m1e02r1c30q1` | complete | 70 | 9/8 | missing report.md; analysis failed in run.log |
| `20261116_0218_dw_m0e02r1c30q0` | complete | 70 | 9/8 | missing report.md; analysis failed in run.log |
| `20261116_0218_dw_m0e02r1c30q1` | complete | 70 | 9/8 | missing report.md; analysis failed in run.log |
| `20261206_0110_timing_flagship_70ep_c32` | complete | 70 | 0/8 | missing report.md; missing figure slots 01,02,03,04,05,06,07,09 |
| `20261206_0231_timing_scale_3ep_c64` | complete | 3 | 0/8 | missing report.md; missing figure slots 01,02,03,04,05,06,07,09 |

### Ready Remediation Commands

```bash
# 20261114_0349_dp_m1e10q0: analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/Pareto/K4_opt/C20/default/e10/20261114_0349_dp_m1e10q0
# 20261114_0352_dw_m1e10q1: analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/with_QED/WS/K4_opt/C20/default/e10/20261114_0352_dw_m1e10q1
# 20261114_0353_dp_m0e05q0: analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/Pareto/K4_raw/C20/default/e05/20261114_0353_dp_m0e05q0
# 20261114_0353_dp_m0e05q1: analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/with_QED/PRCD/K4_raw/C20/default/e05/20261114_0353_dp_m0e05q1
# 20261114_0353_dp_m0e10q0: analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/Pareto/K4_raw/C20/default/e10/20261114_0353_dp_m0e10q0
# 20261114_0353_dp_m0e10q1: analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/with_QED/PRCD/K4_raw/C20/default/e10/20261114_0353_dp_m0e10q1
# 20261114_0353_dp_m1e05q1: analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/with_QED/PRCD/K4_opt/C20/default/e05/20261114_0353_dp_m1e05q1
# 20261114_0353_dw_m1e10q0: analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/WS/K4_opt/C20/default/e10/20261114_0353_dw_m1e10q0
# 20261114_0354_dp_m1e05q0: analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/Pareto/K4_opt/C20/default/e05/20261114_0354_dp_m1e05q0
# 20261114_0354_dw_m1e05q0: analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/WS/K4_opt/C20/default/e05/20261114_0354_dw_m1e05q0
# 20261114_0354_dw_m1e05q1: analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/with_QED/WS/K4_opt/C20/default/e05/20261114_0354_dw_m1e05q1
# 20261114_0358_dw_m0e10q0: analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/WS/K4_raw/C20/default/e10/20261114_0358_dw_m0e10q0
# 20261114_0409_dw_m0e10q1: analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/with_QED/WS/K4_raw/C20/default/e10/20261114_0409_dw_m0e10q1
# 20261114_0410_dw_m0e05q0: analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/WS/K4_raw/C20/default/e05/20261114_0410_dw_m0e05q0
# 20261114_0411_dw_m0e05q1: analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/with_QED/WS/K4_raw/C20/default/e05/20261114_0411_dw_m0e05q1
# 20261116_0113_dp_m1e10q1: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/QED/PRCD/K4_opt/C20/default/e10/20261116_0113_dp_m1e10q1
# 20261116_0123_dp_m1e02r4c20q0: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/no_QED/PRCD/K4_opt/C20/default/e02/20261116_0123_dp_m1e02r4c20q0
# 20261116_0134_dp_m1e02r1c20q0: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/no_QED/PRCD/K1_opt/C20/default/e02/20261116_0134_dp_m1e02r1c20q0
# 20261116_0134_dp_m1e02r4c30q0: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/no_QED/PRCD/K4_opt/C30/default/e02/20261116_0134_dp_m1e02r4c30q0
# 20261116_0136_dp_m1e02r4c30q1: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/QED/PRCD/K4_opt/C30/default/e02/20261116_0136_dp_m1e02r4c30q1
# 20261116_0145_dp_m0e02r4c20q1: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/QED/PRCD/K4_raw/C20/default/e02/20261116_0145_dp_m0e02r4c20q1
# 20261116_0145_dp_m0e02r4c30q0: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/no_QED/PRCD/K4_raw/C30/default/e02/20261116_0145_dp_m0e02r4c30q0
# 20261116_0145_dp_m0e02r4c30q1: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/QED/PRCD/K4_raw/C30/default/e02/20261116_0145_dp_m0e02r4c30q1
# 20261116_0146_dp_m1e02r1c30q0: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/no_QED/PRCD/K1_opt/C30/default/e02/20261116_0146_dp_m1e02r1c30q0
# 20261116_0146_dp_m1e02r1c30q1: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/QED/PRCD/K1_opt/C30/default/e02/20261116_0146_dp_m1e02r1c30q1
# 20261116_0156_dp_m0e02r1c30q1: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/QED/PRCD/K1_raw/C30/default/e02/20261116_0156_dp_m0e02r1c30q1
# 20261116_0156_dw_m1e02r1c20q0: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/no_QED/WS/K1_opt/C20/default/e02/20261116_0156_dw_m1e02r1c20q0
# 20261116_0156_dw_m1e02r4c20q1: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/QED/WS/K4_opt/C20/default/e02/20261116_0156_dw_m1e02r4c20q1
# 20261116_0156_dw_m1e02r4c30q1: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/QED/WS/K4_opt/C30/default/e02/20261116_0156_dw_m1e02r4c30q1
# 20261116_0157_dw_m1e02r4c20q0: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/no_QED/WS/K4_opt/C20/default/e02/20261116_0157_dw_m1e02r4c20q0
# 20261116_0157_dw_m1e02r4c30q0: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/no_QED/WS/K4_opt/C30/default/e02/20261116_0157_dw_m1e02r4c30q0
# 20261116_0205_dw_m1e02r1c30q0: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/no_QED/WS/K1_opt/C30/default/e02/20261116_0205_dw_m1e02r1c30q0
# 20261116_0206_dw_m1e02r1c30q1: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/QED/WS/K1_opt/C30/default/e02/20261116_0206_dw_m1e02r1c30q1
# 20261116_0218_dw_m0e02r1c30q0: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/no_QED/WS/K1_raw/C30/default/e02/20261116_0218_dw_m0e02r1c30q0
# 20261116_0218_dw_m0e02r1c30q1: missing report.md; analysis failed in run.log
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/QED/WS/K1_raw/C30/default/e02/20261116_0218_dw_m0e02r1c30q1
# 20261206_0110_timing_flagship_70ep_c32: missing report.md; missing figure slots 01,02,03,04,05,06,07,09
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/new_runs/20261206_0110_timing_flagship_70ep_c32
# 20261206_0231_timing_scale_3ep_c64: missing report.md; missing figure slots 01,02,03,04,05,06,07,09
python -m _david.code.analysis /home/kolar/DrugEx/_david/output/new_runs/20261206_0231_timing_scale_3ep_c64
```

## Runs With Scoring Timeouts or High Zero-Conformer Drop Counts (76)

| run | scoring_timeouts | zero_conf_mols | dropped/total |
|---|---:|---:|---:|
| `20261112_2244_wcw_e05s50q0` | 0 | 22 | 2453/1987956 |
| `20261111_0445_p_m1e10r1c10q1` | 0 | 21 | 793/1011087 |
| `20261111_0441_p_m1e10r4c10q1` | 0 | 20 | 979/1211237 |
| `20261111_0444_p_m1e10r1c20q0` | 0 | 20 | 1702/2125083 |
| `20261112_0918_w_e05q1` | 0 | 20 | 3448/2295778 |
| `20261112_2121_wcm_e10fdq0` | 0 | 19 | 2981/2306903 |
| `20261112_2246_wcm_e20foq1` | 0 | 19 | 2777/2273242 |
| `20261113_0029_wcw_e10s50q0` | 0 | 19 | 2987/2306912 |
| `20261111_0610_c_e00ffs10q0` | 0 | 18 | 952/950697 |
| `20261112_0306_p_m1e10r1c30q0` | 0 | 18 | 2199/3447537 |
| `20261112_1453_wcm_e05fdq1` | 0 | 18 | 4182/2246836 |
| `20261112_2123_wcm_e10foq0` | 0 | 18 | 3167/2337141 |
| `20261112_2254_wcw_e20s20q1` | 0 | 18 | 2179/1694462 |
| `20261112_2320_wso_e10c10q1` | 0 | 18 | 2511/1239703 |
| `20261111_0444_p_m1e10r1c10q0` | 0 | 17 | 970/1370764 |
| `20261111_0444_p_m1e10r1c20q1` | 0 | 17 | 1255/1994202 |
| `20261112_0455_p_m1e10r1c30q1` | 0 | 17 | 1800/2824288 |
| `20261112_2135_wcm_e20fdq1` | 0 | 17 | 1938/1694274 |
| `20261112_2308_wso_e05c10q1` | 0 | 17 | 1884/1269122 |
| `20261112_2309_wcw_e20s50q1` | 0 | 17 | 2094/1607145 |
| `20261111_0434_p_m1e10r4c10q0` | 0 | 16 | 1318/1315844 |
| `20261111_0443_p_m1e10r4c20q0` | 0 | 16 | 1828/2016811 |
| `20261111_0529_c_e05ffs20q1` | 0 | 16 | 1159/1903746 |
| `20261112_2133_wcm_e20ffq0` | 0 | 16 | 2970/1973987 |
| `20261112_2135_wcm_e20foq0` | 0 | 16 | 2062/1857834 |
