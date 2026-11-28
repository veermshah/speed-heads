# Environments

Two venvs per GPU machine, because vLLM 0.34.0 pins `torch==2.14.0` and speculators 0.9.0
pins `torch<=2.14.1` with different extras. Exact `pip freeze` output is committed here after
the first install on each machine and saved with every run.

| File | Machine | Contents |
|---|---|---|
| `vllm-spark.in` | DGX Spark (aarch64, GB10) | vLLM serving, regeneration, hidden-state extraction, benchmarks |
| `speculators-spark.in` | DGX Spark | training |
| `vllm-h100.in` | rented H100 (x86_64) | benchmarks only |

After installing: `pip freeze > env/<name>.lock.txt` and record `nvidia-smi` driver and CUDA versions in `env/<machine>.hw.txt`.
