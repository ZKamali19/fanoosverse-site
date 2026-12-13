"""
ASGI entry point of the chat API (core/api).

Builds the application from environment variables. Used by uvicorn:
    uvicorn core.api.asgi:app --port 8000 --workers 2
"""

from .main import create_app

app = create_app()
