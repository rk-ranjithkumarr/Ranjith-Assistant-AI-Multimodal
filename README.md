# RANJITH ASSISTANT AI: Multimodal Intelligence Engine
Local, CPU-first image understanding with Flask, PyTorch, BLIP, CLIP, ResNet50 and FAISS.

`Browser -> Flask API (app/main.py) -> Engine (app/models.py) + Store (app/store.py: SQLite, FAISS)`

## Run (Windows CMD, Python 3.11 from python.org)
Extract the ZIP, then:

    cd path\to\multimodal-ai-intelligence
    code .
    py -3.11 -m venv venv
    venv\Scripts\activate
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    python run.py

Open http://127.0.0.1:5000 (or double-click START_WINDOWS.bat). The database and folders are created automatically.
Tests: `python -m pytest`

## Settings and GPU
`set APP_DEVICE=cpu` (or `cuda`; default auto), `set APP_PORT=5001`.
NVIDIA: `pip install torch==2.4.1 torchvision==0.19.1 --force-reinstall --index-url https://download.pytorch.org/whl/cu121`

## Models (download on first use; approximate sizes; check each model card for licence)
BLIP caption ~1 GB, BLIP VQA ~1.5 GB, CLIP ViT-B/32 ~600 MB, ResNet50 ~100 MB.
Suggest 8 GB RAM minimum and 8 GB free disk. CPU inference can take several seconds or more.

## API
POST /api/upload (form field `file`), /api/classify/{id}, /api/caption/{id} {long}, /api/vqa/{id} {question},
/api/search {query}, /api/similar/{id}, /api/compare {a,b}; GET /api/stats

## Troubleshooting
- `py` not found: reinstall Python 3.11 with the launcher enabled.
- First request fails: check internet access for the model download.
- Out of memory: restart and use one feature at a time.

## Extending
Add a model in `Engine.load` plus a method and a route. A new modality gets its own embed method and table.

## Limitations
Models can be wrong. No VQA confidence or grounding. Similarity scores are not probabilities. ImageNet labels only. Local single-user use, not hardened for the internet.

## Roadmap and status
- [x] Classification, captioning, VQA, CLIP search, basic comparison, basic analytics, upload checks
- [ ] Object detection, image quality, batch captioning
- [ ] Multimodal chat with history and export
- [ ] PDF, OCR and document Q&A
- [ ] Evaluation metrics, benchmarks, training pipelines, model registry
- [ ] Full 12-page UI, screenshots, samples, licence, contribution guide
- [ ] Audio, video, RAG, agents
