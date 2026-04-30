# GPU-FHE 显存三大项阶段性报告（基于当前已完成样本）

## 1. 数据范围与状态
- 当前分析文件: memory_sweep_summary_20260412_131534.csv
- 已落盘样本: 94
- 成功样本: 93
- 失败样本: 1
- 失败类型: timeout (case_092)
- 失败参数: logN=17, dnum=3, log_bs_slots=14, level_budget=(8,8), encode_bs_fft=1, auto_load_keys=1, rot_list_limit=60
- 失败原因说明: 单 case 超过 1800 秒超时阈值（运行时约 1806 秒），属于计算时长限制，不是代码逻辑错误。

## 2. 三大项定义（CUDA 口径）
设
- total = ctx_total_known_cuda_mb
- encode = ctx_encode_cache_cuda_mb
- rotkey = ctx_rotation_keys_cuda_mb

则
- base = total - encode - rotkey

三大项即: encode, base, rotkey。

## 3. 测量方法
1) 对每个 case，在 STOP_AFTER_CONTEXT=1 下仅加载 FHE context，不进入训练/推理阶段。
2) 从日志中的 [CTX-BREAKDOWN] 读取对象级显存分量。
3) 写入 summary CSV，形成逐 case 的结构化数据。
4) 对成功样本进行三大项统计与拟合。

该方法的核心是“对象级分解 + 统一 CSV 采样”，避免只看总显存导致的归因混淆。

## 4. 当前主要结果（93 个成功样本）
### 4.1 全体样本统计（MB）
- total: min=76.57, mean=8742.98, median=3790.63, max=47664.44
- encode: min=7.76, mean=2102.93, median=451.63, max=17662.01
- base: min=64.56, mean=690.88, median=603.55, max=1735.89
- rotkey(cuda): min=0.00, mean=5949.17, median=0.00, max=39809.00

### 4.2 按 AUTO_LOAD_KEYS 分组（MB）
AUTO_LOAD_KEYS=0 (n=53)
- encode mean=1823.78
- base mean=588.16
- rotkey(cuda) mean=0.00

AUTO_LOAD_KEYS=1 (n=40)
- encode mean=2472.81
- base mean=826.98
- rotkey(cuda) mean=13831.82

结论: AUTO_LOAD_KEYS 从 0 切到 1 后，rotkey 由 CPU 驻留转为 CUDA 驻留，成为总显存抬升主因。

## 5. 三大项拟合公式

### 5.1 base
#### A) 结构精确式（推荐）
base = total - encode - rotkey

并且在组件级上可写为
base ≈ keyswitch_mult + ntt_tables + workspace_outputs + misc

其中
- keyswitch_mult_MB = 2 * dnum * (L+K) * N * 8 / 2^20
- ntt_tables_MB = 4 * (L+K) * N * 8 / 2^20

#### B) 参数回归式（当前样本拟合）
base_MB = -6.8792 + 59.2528*(N*(L+K)*dnum/2^20) + 65.4612*(N*(L+K)/2^20) + 249.4121*(N/2^20) + 0.1166*b + 0.5572*lb_sum

拟合误差
- MAE=2.113 MB
- RMSE=2.662 MB
- MaxAbsErr=7.651 MB

### 5.2 rotkey
#### A) 结构精确式（推荐）
rotkey_cuda_MB = I(auto_load_keys=1) * [ sum_k(2*beta_k*(limb_k+K)*N*8)/2^20 + rot_key_count*N*4/2^20 ]

在当前配置下，beta 和 limb 近似统一时可写为
rotkey_cuda_MB ≈ I(auto=1) * [ rot_key_count * (2*dnum*(L+K)*N*8)/2^20 + rot_key_count*N*4/2^20 ]

#### B) 回归验证（当前样本）
rotkey_cuda_MB = 0.00019 + 1.00000*term_rot + 0.99999*term_pre
- term_rot = auto * rot_key_count * dnum * (L+K) * N * 16 / 2^20
- term_pre = auto * rot_key_count * N * 4 / 2^20

拟合误差
- MAE=0.00034 MB
- RMSE=0.00089 MB
- MaxAbsErr=0.00482 MB

说明: rotkey 项与结构公式几乎完全一致，可视为“精确拟合”。

### 5.3 encode
当前这轮数据（20260412_131534）在采样策略下没有形成同参 enc_fft=0/1 成对点，故“ΔFFT 配对拟合”无法直接在本轮完成。

因此给出两层方案:

#### A) 当前轮可用拟合（分模型）
- enc_fft=0:
  encode_MB = -15.7700 - 5.9619*(N*(L+K)/2^20) + 3.6923*(2^b/1024) + 11008.4772*(N/(lb_sum*2^20)) - 14.4926*auto
  误差: MAE=34.8868 MB, RMSE=49.7299 MB

- enc_fft=1:
  encode_MB = -159.4205 + 238.8076*(N*(L+K)/2^20) + 45.4324*(2^b/1024) + 419621.2785*(N/(lb_sum*2^20)) - 292.2629*auto
  误差: MAE=1045.4454 MB, RMSE=1556.5664 MB

说明: encode 的跨模式方差非常大，分模型虽可用但精度一般。

#### B) 推荐精确拟合流程（配对设计）
从已有成对实验文件 memory_fit_summary_20260410_234305.txt 读取:
- nonfft_coef = [-104.8416, 10.9749, 1.7707, 90.2739]
- fft_extra_coef = [930.3824, 74.3149, 1850.9813]

写作
- encode_nonfft = a0 + a1*(N*(L+K)/2^20) + a2*(2^b/1024) + a3*(10/lb_sum)
- encode_fft_extra = c1*(N*(L+K)/2^20) + c2*(N*(L+K)/2^20)*(b-14) + c3*(N*(L+K)/2^20)*((10/lb_sum)-1)
- encode_total = encode_nonfft + I(enc_fft=1)*encode_fft_extra

该配对法可显著优于直接混合回归，且更可解释。

## 6. 结论（阶段性）
1) 当前样本中，显存主增长项是 rotkey（当 auto_load_keys=1）。
2) base 项可被稳定、低误差地参数化拟合（MAE 约 2.1MB）。
3) rotkey 项可被结构公式近乎精确重建（回归系数接近 1）。
4) encode 项最复杂，建议继续保持成对采样设计来做可解释拟合。

## 7. 后续建议
- 对 case_092 单点补跑时将超时阈值提高到 5400 秒或更高。
- 在当前 sweep 中补充同参 enc_fft=0/1 配对点，提高 encode 拟合精度与可解释性。
