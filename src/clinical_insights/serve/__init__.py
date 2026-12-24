"""HTTP service for context detection (phase 6). Plan: docs/serving_plan.md.

    uv run uvicorn clinical_insights.serve.app:app

Layers: app.py (FastAPI: validation, endpoints, errors) -> engines.py (one Engine
interface; PyTorch now, ONNX Runtime later) -> the model code in context/.
"""
