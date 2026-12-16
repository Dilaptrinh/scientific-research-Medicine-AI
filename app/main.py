import asyncio
import logging
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from app import config
from app.api.routes import router
from app.services.workflow_artifacts import purge_expired_workflow_runs
from app.web import chat_page

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    project_root = Path(__file__).resolve().parents[1]
    runs_root = project_root / "data" / "processed" / "workflow_runs"

    async def cleanup_expired_runs() -> None:
        while True:
            try:
                removed = await asyncio.to_thread(
                    purge_expired_workflow_runs,
                    runs_root,
                )
            except OSError:
                logger.exception("Could not clean expired workflow outputs.")
            else:
                if removed:
                    logger.info("Removed %s expired workflow run(s).", removed)
            await asyncio.sleep(60 * 60)

    await asyncio.to_thread(purge_expired_workflow_runs, runs_root)
    cleanup_task = asyncio.create_task(cleanup_expired_runs())
    try:
        yield
    finally:
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass


app = FastAPI(
    title="Medicine AI Research API",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router, prefix="/api/v1")


@app.get("/", include_in_schema=False)
def index() -> HTMLResponse:
    return chat_page()


def run_web() -> None:
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    print(f"Mở web tại http://{host}:{port}/")
    uvicorn.run("app.main:app", host=host, port=port)


def run_text_rag_cli() -> None:
    from app.services.text_rag import TextRagService

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    project_root = Path(__file__).resolve().parents[1]
    index_dir = project_root / "data" / "text_index"
    service = TextRagService.from_paths(
        index_path=index_dir / "text.index",
        metadata_path=index_dir / "text.json",
    )
    print("Text RAG local - nhập 'thoat' để dừng.")
    while True:
        question = input("\nCâu hỏi: ").strip()
        if not question or question.lower() in {"thoat", "exit", "quit"}:
            print("Đã dừng.")
            return
        answer, medicine_name, source = service.answer(question)
        print(f"\nThuốc: {medicine_name or 'chưa xác định'}")
        print(f"Trả lời:\n{answer}")
        if source:
            print(f"Nguồn: {source}")


def run_gemini_cli() -> None:
    from app.services.gemini_vision import GeminiVisionService

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    image_path = Path(input("Đường dẫn ảnh: ").strip().strip('"'))
    service = GeminiVisionService()
    history = []
    print("Gemini Vision - nhập 'thoat' để dừng.")
    while True:
        question = input("\nBạn: ").strip()
        if not question or question.lower() in {"thoat", "exit", "quit"}:
            print("Đã dừng.")
            return
        answer = service.analyze_file(image_path, question, history)
        print(f"\nGemini: {answer}")
        history.extend([
            {"role": "user", "parts": [{"text": question}]},
            {"role": "model", "parts": [{"text": answer}]},
        ])


if __name__ == "__main__":
    if "--web" in sys.argv:
        run_web()
    elif "--gemini" in sys.argv:
        run_gemini_cli()
    else:
        run_text_rag_cli()
