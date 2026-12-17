# Tesla T4 Verification & Benchmarks (2026-12-17)

Full report and comparison tables: [`docs/colab-t4-2026-12.md`](../../../docs/colab-t4-2026-12.md).

## Files

- [`nvidia_smi.txt`](nvidia_smi.txt) — `Tesla T4` (`15360 MiB`, driver `580.82.07`, CUDA `13.0`)
- [`verify_result.json`](verify_result.json) — `scripts/colab/verify_all.py` on commit `16ac2e9b` (`16 PASS, 0 FAIL, 4 SKIP`; `selftest-gpu`: `3027 checks, 0 failed, 132 skipped, 2895 ok`)
- [`media_probe.json`](media_probe.json) — `/v1/images/generations` (`0.016 s`, `Tesla T4:0`) & `/v1/videos/generations` (`0.06 s`, `4` frames, `Tesla T4:0`)
- [`inkling2_bench.json`](inkling2_bench.json) — `Inkling-2-Mini-UD-IQ2_XXS.gguf` (`fllm_dspark`: `44.59` `u1` / `73.65` `u4` tok/s; `fllm_nodraft`: `32.66` / `54.38` tok/s; `llama_server`: `30.86` / `47.23` tok/s)
- [`compare_result_hf.json`](compare_result_hf.json) — `scripts/colab/compare.py` vs. `vLLM 0.35.0` & `SGLang 1.0.0` on `LFM3-1.7B Hybrid`, `Qwen1.5-MoE-A2.7B-Chat GPTQ-Int4`, `Qwen2.5-7B-Instruct AWQ INT4` (`27/27` cells won by fLLM, commit `fc4e397`)
- [`compare_result_gguf.json`](compare_result_gguf.json) — `scripts/colab/compare.py` vs. `llama.cpp` CUDA on `Llama-3.2-3B-Instruct Q4_K_M`, `Qwen3.5-2B Q4_K_M`, `Llama-3.1-8B-Instruct Q4_K_M` (`27/27` cells won by fLLM, commit `fc4e397`)
