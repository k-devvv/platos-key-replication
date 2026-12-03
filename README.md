# Plato's Key Replication (`D:\plato_key`)

Closed-form semi-orthogonal rotation + global scale for cross-LLM factual key transfer on 6 GB VRAM.

## Environment Setup (`D:\` Only)

```powershell
$env:HF_HOME = "D:\hf_cache"
$env:HF_DATASETS_CACHE = "D:\hf_cache\datasets"
$env:TORCH_HOME = "D:\torch_cache"
$env:PIP_CACHE_DIR = "D:\pip_cache"
$env:TMP = "D:\tmp"
$env:TEMP = "D:\tmp"
```

## Run 300-Fact Pilot

```powershell
cd D:\plato_key
.\.venv\Scripts\python.exe run_pipeline.py --target-facts 300 --batch-size 8 --tag pilot_300
```

## Run Full Dataset (`3,000+` Facts)

```powershell
cd D:\plato_key
.\.venv\Scripts\python.exe run_pipeline.py --target-facts 0 --batch-size 8 --tag full
```
