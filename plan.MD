# Plan: Local ONNX Image Tagger (from hugging-face-original-app.py)

## Context

`hugging-face-original-app.py` is a Gradio + ONNX Runtime web UI for WaifuDiffusion image taggers.
The original downloads models from HuggingFace Hub at runtime, requires internet access, and has
several design issues identified below. The goal is to produce a local-first version (`app.py`)
and a separate download helper (`download_models.py`) that together allow fully offline use.

---

## Critique of the Original

1. **`download_model()` coupled into `Predictor`** — network I/O and model init are separate concerns;
   coupling them prevents testing `load_model()` without internet access.

2. **`del self.model` is an antipattern** (line 134) — `del` drops the name binding but does not
   free memory. The correct idiom is `self.model = None` before reassignment.

3. **Cache key fragility** — `self.last_loaded_repo` is a raw string comparison on HF repo IDs.
   For local paths this breaks on `./models/foo` vs `models/foo` vs absolute path.
   Fix: resolve to canonical `Path` before comparing.

4. **SD-specific paren escaping is unconditional** (lines 223-225) — `replace("(", r"\(")` is
   Stable Diffusion prompt syntax, baked in with no opt-out. Wrong for a general tagger.

5. **No error handling** — corrupt ONNX files, missing CSV columns, or OOM all surface as raw
   Python tracebacks in the Gradio UI.

6. **Dynamic ONNX shape not guarded** — `_, height, width, _ = model.get_inputs()[0].shape` will
   assign `None` when spatial dims are dynamic, silently causing a crash in `prepare_image()`.

7. **`HF_TOKEN = ""`** — empty string fallback may be interpreted differently from `None` by
   `huggingface_hub.hf_hub_download`.

8. **`gr.Examples` references `power.jpg`** — the file doesn't exist locally; silently broken.

9. **No `requirements.txt`** — dependencies are undeclared.

---

## Files to Create

```
FurTag-Furaffinity-SPA/
├── app.py                  # Local version (primary output)
├── download_models.py      # HF download helper (standalone, not imported by app.py)
├── requirements.txt        # Runtime deps for app.py
└── models/                 # Populated by download_models.py or manually
    └── <model-name>/
        ├── model.onnx
        └── selected_tags.csv
```

---

## `requirements.txt`

```
gradio>=4.0.0
numpy>=1.24.0
onnxruntime>=1.16.0
pandas>=2.0.0
Pillow>=10.0.0
# GPU alternatives (mutually exclusive with onnxruntime above):
# onnxruntime-gpu>=1.16.0
# onnxruntime-directml>=1.16.0
```

Note: `huggingface-hub` is intentionally absent from `app.py`'s deps; it belongs only in
`download_models.py`.

---

## `app.py` Changes

### `Predictor` class

**`__init__`**: accept `models_dir: Path`; store as `self.models_dir = models_dir.resolve()`;
cache key changes from `last_loaded_repo: str` to `last_loaded_path: Path | None`.

**Remove `download_model()`** entirely from the class.

**`load_model(self, model_name: str)`**:
```python
model_dir = self.models_dir / model_name
model_path = (model_dir / MODEL_FILENAME).resolve()
csv_path   = (model_dir / LABEL_FILENAME).resolve()

if model_path == self.last_loaded_path:
    return  # already loaded

if not csv_path.is_file():
    raise FileNotFoundError(f"Labels file not found: {csv_path}")
if not model_path.is_file():
    raise FileNotFoundError(f"Model file not found: {model_path}")

self.model = None   # drop reference before loading new (fixes del antipattern)
self.model = rt.InferenceSession(str(model_path))   # onnxruntime needs str, not Path

_, height, width, _ = self.model.get_inputs()[0].shape
self.model_target_size = height if height is not None else 448   # guard dynamic shapes
self.last_loaded_path = model_path
```

**`predict()`**: rename `model_repo` param → `model_name`; remove SD paren escaping; guard on
empty `model_name` with `gr.Error(...)`.

### New `scan_models_dir(models_dir: Path) -> list[str]`

Module-level function (not on Predictor). Scans for subdirectories that contain both
`model.onnx` and `selected_tags.csv`. Warns about incomplete entries. Returns sorted list of
subdirectory names.

### CLI args (`parse_args`)

Add:
- `--models-dir` (`type=Path`, default `./models`)
- `--share` (`action="store_true"`) for `demo.launch(share=...)`

### Gradio UI changes

- Dropdown choices: `scan_models_dir(models_dir)` instead of 12 hard-coded HF repo strings
- Add **Refresh button** that calls `scan_models_dir()` and updates dropdown choices
- Show warning markdown when `available_models` is empty
- **Remove `gr.Examples`** (references non-existent `power.jpg` and HF repo strings)
- SD paren escaping: remove entirely, or add opt-in checkbox
- `demo.queue(max_size=1)` (local single-user; original was 10)
- `demo.launch(share=args.share)`

---

## `download_models.py`

Standalone script. Never imported by `app.py`. Contains a `KNOWN_MODELS` dict mapping short
friendly names → HF repo IDs (the 12 from the original, now the only canonical location for them).

Key CLI args:
- `--list` — print all known model names and exit
- `--model <name>` — download by short name (repeatable)
- `--repo <repo_id>` — download arbitrary HF repo not in the known list (repeatable)
- `--all` — download all known models
- `--models-dir` — destination dir (default `./models`)
- `--token` — HF token (falls back to `HF_TOKEN` env var, then `None` for unauthenticated)

Token resolution: `--token` > `HF_TOKEN` env var > `None` (not `""`).

Each model downloads into `models_dir/<repo_name>/` with `model.onnx` + `selected_tags.csv`.
Already-present files are skipped. Download errors accumulate and are reported at the end with
non-zero exit code.

---

## Summary of Changes (original → app.py)

| Area | Original | New |
|---|---|---|
| `import huggingface_hub` | Present | Removed |
| HF `*_REPO` constants | 12 globals | Removed (live in `download_models.py`) |
| `HF_TOKEN` | Module-level env read | Removed |
| `Predictor.__init__` | `(self)` | `(self, models_dir: Path)` |
| `Predictor.download_model` | Calls HF Hub | Removed |
| `Predictor.load_model` | Repo string, calls download | Local dir name, reads local paths |
| Cache key | String comparison | Resolved `Path` comparison |
| `del self.model` | Present (antipattern) | `self.model = None` |
| Dynamic shape guard | None | `height if height is not None else 448` |
| SD paren escaping | Always | Removed (or opt-in checkbox) |
| Dropdown | 12 hard-coded HF strings | `scan_models_dir()` result |
| Refresh | Not possible | Refresh button re-scans dir |
| `gr.Examples` | `power.jpg` + HF string | Removed |
| Error handling | None | `gr.Error` + `FileNotFoundError` |

---

## Verification

1. **No models present**: run `python app.py` → UI shows warning, no crash
2. **Download one model**: `python download_models.py --model wd-swinv2-tagger-v3` → creates
   `models/wd-swinv2-tagger-v3/model.onnx` and `models/wd-swinv2-tagger-v3/selected_tags.csv`
3. **Run app**: `python app.py` → dropdown shows `wd-swinv2-tagger-v3`; upload an image; tags appear
4. **Refresh**: add another model dir manually, click Refresh → dropdown updates without restart
5. **Custom models dir**: `python app.py --models-dir /path/to/other/models` → scans that dir
6. **`--list`**: `python download_models.py --list` → prints all 12 known model names and exits
7. **Paren handling**: tag output for `artist (circle)` should be `artist (circle)`, not `artist \(circle\)`
