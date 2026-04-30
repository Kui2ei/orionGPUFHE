# AESPA CUDA Memory Study

This folder collects the current `aespa_cuda.py` memory study outputs in one place.

## What is included

- `aespa_memory_report_20260427.summary.md`
  Consolidated human-readable summary across all selected runs.
- `aespa_memory_report_20260427.combined.csv`
  Row-level merged data from the selected sweep summaries.
- `aespa_memory_report_20260427.grouped.csv`
  Grouped statistics by parameter combination.
- `aespa_memory_report_20260427_full.summary.md`
  Updated consolidated report including the later `20260427_161938` sweep.
- `aespa_memory_report_20260427_full.combined.csv`
  Updated merged dataset including the later `20260427_161938` sweep.
- `aespa_memory_report_20260427_full.grouped.csv`
  Updated grouped statistics including the later `20260427_161938` sweep.
- `aespa_rotkey_share_20260427.png`
  Figure showing how `rotation_keys` grows into the dominant CUDA-memory block as `rot_list_limit` increases.
- `aespa_rotkey_share_plot_data_20260427.csv`
  Exact plot data behind the `rot_list_limit` rotkey-share figure.
- `aespa_auto_load_keys_baseline_20260427.png`
  Figure showing the baseline A/B split for `AUTO_LOAD_KEYS=0` vs `1`.
- `aespa_auto_load_keys_baseline_plot_data_20260427.csv`
  Exact plot data behind the `AUTO_LOAD_KEYS` baseline figure.
- `aespa_logN_dnum_joint_20260427.png`
  Figure showing the new `logN x dnum` joint-sweep trends.
- `aespa_logN_dnum_joint_plot_data_20260427.csv`
  Exact plot data behind the `logN x dnum` joint-sweep figure.
- `aespa_encode_bs_fft_effect_20260427.png`
  Figure summarizing the overall `ENCODE_BS_FFT` effect across the selected runs.
- `aespa_encode_bs_fft_effect_plot_data_20260427.csv`
  Exact plot data behind the `ENCODE_BS_FFT` effect figure.
- `aespa_rotkey_share_logn_dnum_20260427_161938.png`
  Figure showing rotkey dominance across `logN x dnum`.
- `aespa_rotkey_share_logn_dnum_plot_data_20260427_161938.csv`
  Exact plot data behind the `logN x dnum` rotkey-share figure.
- `memory_sweep_summary_20260426_235937.csv`
  Main 48-case baseline sweep.
- `memory_sweep_summary_20260427_113732.csv`
  `AUTO_LOAD_KEYS` A/B comparison.
- `memory_sweep_summary_20260427_114146.csv`
  `ROT_LIST_LIMIT` gradient under `AUTO_LOAD_KEYS=1`.
- `memory_sweep_summary_20260427_115558.csv`
  Retry of `rot_list_limit=20` after one contaminated OOM run.
- `memory_sweep_summary_20260427_161938.csv`
  Joint `logN x dnum` sweep under `AUTO_LOAD_KEYS=1`.
- Matching `memory_sweep_process_*.csv`
  Per-case runtime/process metadata.
- Matching `memory_fail_summary_*.txt`
  Failure summaries. The only failure in this set was a one-off CUDA OOM caused by low free GPU memory at process start, and it was later retried successfully.

## Coverage

- Total selected cases: `67`
- Successful cases: `66`
- Parameters covered:
  `logN in {14,15,16}`
  `dnum in {1,2}`
  `log_bs_slots in {12,13,14,15}`
  `level_budget in {(3,3),(4,4),(5,5)}`
  `encode_bs_fft in {0,1}`
  `auto_load_keys in {0,1}`
  `rot_list_limit in {10,20,30,50,70,90,107}`
  joint `AUTO_LOAD_KEYS=1` study with
  `logN in {14,15,16}`, `dnum in {1,2,3}`,
  fixed `log_bs_slots=13`, `level_budget=(5,5)`, `encode_bs_fft=1`, `rot_list_limit=30`
- Not covered here:
  `NO_BS=1`

## Main conclusions

1. `AUTO_LOAD_KEYS=1` is a major CUDA-memory switch.
   On the baseline point `logN=16, dnum=1, log_bs_slots=15, level_budget=(5,5), encode_bs_fft=1, rot_list_limit=30`:
   `AUTO_LOAD_KEYS=0` -> `load_delta_alloc_mb = 5285.42`
   `AUTO_LOAD_KEYS=1` -> `load_delta_alloc_mb = 10559.67`
   The increase is `5274.25 MB`, which matches the rotation-key block moving from CPU to CUDA.

2. `ENCODE_BS_FFT=1` adds a large fixed CUDA base through `encode_cache`.
   Across the selected runs:
   `encode_bs_fft=0` average alloc delta: `432.76 MB`
   `encode_bs_fft=1` average alloc delta: `5661.01 MB`
   In the main `logN=16, dnum=1, log_bs_slots=15, level_budget=(5,5)` line, `encode_cache` stays near `4656.01 MB`.

3. Under `AUTO_LOAD_KEYS=1`, increasing `rot_list_limit` mostly increases CUDA memory through rotation keys, while `encode_cache` stays almost constant.
   For the baseline line `logN=16, dnum=1, log_bs_slots=15, level_budget=(5,5), encode_bs_fft=1, auto_load_keys=1`:
   `rot_list_limit=10` -> `alloc=9114.67 MB`, `rot_cuda=3829.25 MB`, `rot_key_count=53`
   `rot_list_limit=20` -> `alloc=9837.17 MB`, `rot_cuda=4551.75 MB`, `rot_key_count=63`
   `rot_list_limit=30` -> `alloc=10559.67 MB`, `rot_cuda=5274.25 MB`, `rot_key_count=73`
   `rot_list_limit=50` -> `alloc=11932.42 MB`, `rot_cuda=6647.00 MB`, `rot_key_count=92`
   `rot_list_limit=70` -> `alloc=13305.17 MB`, `rot_cuda=8019.75 MB`, `rot_key_count=111`
   `rot_list_limit=90` -> `alloc=14677.92 MB`, `rot_cuda=9392.50 MB`, `rot_key_count=130`
   `rot_list_limit=107` -> `alloc=15906.17 MB`, `rot_cuda=10620.75 MB`, `rot_key_count=147`

4. On that same line, the observed increase is nearly linear in the added rotation-key count:
   about `72.25 MB` per extra loaded rotation key.

5. In the new joint `logN x dnum` sweep, `dnum` increases CUDA memory mainly through the loaded rotkey block.
   For fixed `log_bs_slots=13`, `level_budget=(5,5)`, `encode_bs_fft=1`, `auto_load_keys=1`, `rot_list_limit=30`:
   `logN=14`: `2537.17 -> 3065.20 -> 3606.76 MB` as `dnum=1 -> 2 -> 3`
   `logN=15`: `5775.17 -> 7152.45 -> 8545.38 MB`
   `logN=16`: `11567.67 -> 13993.45 -> 17207.38 MB`

6. The loaded-rotkey size per key follows a very clean pattern in that sweep:
   `logN=14`: about `18.06 / 27.06 / 36.06 MB per key` for `dnum=1/2/3`
   `logN=15`: about `36.13 / 54.13 / 72.13 MB per key`
   `logN=16`: about `72.25 / 108.25 / 144.25 MB per key`
   This strongly supports modeling `M_rotkeys` directly as a function of both `2^logN` and `dnum`.

7. The new rotkey-share figure makes the “rotkey is the majority” point explicit.
   In the `logN x dnum` sweep, rotkey share of known CUDA memory is:
   `logN=14`: `55.5% -> 71.0% -> 78.0%`
   `logN=15`: `60.6% -> 75.1% -> 81.4%`
   `logN=16`: `60.8% -> 75.3% -> 81.5%`
   So once `dnum >= 2`, `rotation_keys` is already the clear majority block.

8. The picture set now covers the main conclusions from four complementary angles:
   `aespa_auto_load_keys_baseline_20260427.png`
   `aespa_rotkey_share_20260427.png`
   `aespa_logN_dnum_joint_20260427.png`
   `aespa_encode_bs_fft_effect_20260427.png`

## Recommended files to read first

1. `aespa_memory_report_20260427.summary.md`
   Best single entry point.
2. `aespa_memory_report_20260427_full.summary.md`
   Best updated summary including the later `logN x dnum` sweep.
3. `aespa_auto_load_keys_baseline_20260427.png`
   Best quick picture for the `AUTO_LOAD_KEYS` switch effect.
4. `aespa_logN_dnum_joint_20260427.png`
   Best quick picture for the new `logN x dnum` conclusion.
5. `aespa_rotkey_share_logn_dnum_20260427_161938.png`
   Best visual proof that `rotation_keys` dominates across `logN x dnum`.
6. `aespa_rotkey_share_20260427.png`
   Best visual proof that `rotation_keys` becomes the largest CUDA-memory block as `rot_list_limit` grows.
7. `aespa_encode_bs_fft_effect_20260427.png`
   Best quick picture for the overall `ENCODE_BS_FFT` gap.
8. `aespa_memory_report_20260427_full.grouped.csv`
   Best for comparing parameter groups.
9. `memory_sweep_summary_20260427_113732.csv`
   Best for isolating `AUTO_LOAD_KEYS`.
10. `memory_sweep_summary_20260427_114146.csv`
   Best for isolating `ROT_LIST_LIMIT`.
11. `memory_sweep_summary_20260427_161938.csv`
   Best for isolating the `logN x dnum` effect when rotkeys are fully loaded on CUDA.

## Good next studies

1. `AUTO_LOAD_KEYS=1` sweep over `rot_list_limit x logN`
   This isolates how per-key size scales with ring dimension.

2. `AUTO_LOAD_KEYS=1` sweep over `rot_list_limit x dnum`
   This isolates how per-key size changes when the key-switch decomposition changes.

3. `encode_bs_fft x log_bs_slots x level_budget`
   This is the cleanest way to model the `encode_cache` term more precisely.
