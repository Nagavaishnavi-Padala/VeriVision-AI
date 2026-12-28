import logging
import tempfile
import threading

from contextlib import asynccontextmanager
from pathlib import Path
from fastapi.staticfiles import StaticFiles

import yaml

from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Request,
    UploadFile,
)

from backend.upload_validator import (
    save_validated_upload
)

from backend.model_service import (
    ModelService
)


from backend.experimental_service import (
    ExperimentalService,
    MODEL_NAMES,
    BASELINE,
    DISCLAIMER as RESEARCH_DISCLAIMER,
)


ROOT = Path(__file__).resolve().parents[1]

LOGGER = logging.getLogger(__name__)


def create_app(
    predictor_factory=None,
    work_directory=None,
    upload_config=None,
    explanation_config=None,
):

    config = yaml.safe_load(
        (
            ROOT / "configs/backend.yaml"
        ).read_text(
            encoding="utf-8"
        )
    )

    if upload_config is None:

        upload_config = config["upload"]

    if explanation_config is None:

        explanation_config = yaml.safe_load(
            (
                ROOT /
                config["paths"][
                    "explanation_config"
                ]
            ).read_text(
                encoding="utf-8"
            )
        )

    if work_directory is None:

        work_directory = (
            ROOT /
            config["paths"]["work_directory"]
        )

    work_directory = Path(
        work_directory
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):

        work_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        LOGGER.info(
            "Loading VeriVision AI model"
        )

        if predictor_factory is None:

            from src.models.image_predictor import (
                ImagePredictor
            )

            predictor = ImagePredictor()

        else:

            predictor = predictor_factory()

        app.state.service = ModelService(
            predictor,
            explanation_config,
            work_directory
        )

        app.state.experimental_service = (
            ExperimentalService(predictor)
        )

        app.state.inference_lock = (
            threading.Lock()
        )

        app.state.work_directory = (
            work_directory
        )

        LOGGER.info(
            "VeriVision AI model ready"
        )

        try:

            yield

        finally:

            app.state.service = None

    app = FastAPI(
        title=config["application"]["name"],
        version=config["application"]["version"],
        description=(
            "Zero-shot anomaly-based "
            "image authentication API."
        ),
        lifespan=lifespan
    )

    @app.get("/")
    def home():

        return {
            "application": "VeriVision AI",
            "message": "Backend is running.",
            "documentation": "/docs",
        }

    @app.get("/api/health")
    def health(request: Request):

        service = getattr(
            request.app.state,
            "service",
            None
        )

        if service is None:

            raise HTTPException(
                status_code=503,
                detail="Model is not ready."
            )

        return {
            "status": "healthy",
            "model_ready": True,
            "threshold": service.threshold,
            "version": config[
                "application"
            ]["version"],
        }

    @app.get("/api/models")
    def available_models(request: Request):

        return {
            "models": (
                request.app.state.experimental_service
                .available_models()
            ),
            "default": BASELINE,
        }

    def process_image(
        request,
        file,
        explain=False,
        model=BASELINE
    ):

        if model not in MODEL_NAMES:

            raise HTTPException(
                status_code=400,
                detail="Unknown detection model."
            )

        if explain and model != BASELINE:

            raise HTTPException(
                status_code=400,
                detail=(
                    "Forensic explanation is available "
                    "only for the original fusion model."
                )
            )

        service = request.app.state.service

        lock = request.app.state.inference_lock

        # Only one inference request at a time.

        if not lock.acquire(
            blocking=False
        ):

            raise HTTPException(
                status_code=503,
                detail=(
                    "The model is busy. "
                    "Please try again."
                )
            )

        try:

            with tempfile.TemporaryDirectory(
                dir=work_directory
            ) as directory:

                directory = Path(directory)

                path, metadata = (
                    save_validated_upload(
                        file,
                        directory,
                        upload_config
                    )
                )

                if explain:

                    max_side = (
                        explanation_config[
                            "visualization"
                        ]["max_image_side"]
                    )

                    width = metadata["width"]
                    height = metadata["height"]

                    ratio = min(
                        1.0,
                        max_side / max(width, height)
                    )

                    smallest_dimension = int(
                        min(width, height) * ratio
                    )

                    if smallest_dimension < (
                        upload_config["min_dimension"]
                    ):

                        raise HTTPException(
                            status_code=422,
                            detail=(
                                "Image aspect ratio is "
                                "too extreme for "
                                "explanation generation."
                            )
                        )

                    result = service.explain(
                        path,
                        metadata,
                        directory / "explanation"
                    )

                    result.update({
                        "model_id": BASELINE,
                        "model_name": MODEL_NAMES[BASELINE],
                        "experimental": False,
                        "approved_for_deployment": False,
                        "disclaimer": RESEARCH_DISCLAIMER,
                    })

                    return result

                if model != BASELINE:

                    try:

                        return (
                            request.app.state
                            .experimental_service.predict(
                                path, metadata, model
                            )
                        )

                    except FileNotFoundError:

                        raise HTTPException(
                            status_code=503,
                            detail="Experimental model unavailable."
                        )

                result = service.predict(
                    path,
                    metadata
                )

                result.update({
                    "model_id": BASELINE,
                    "model_name": MODEL_NAMES[BASELINE],
                    "experimental": False,
                    "approved_for_deployment": False,
                    "disclaimer": RESEARCH_DISCLAIMER,
                })

                return result

        except HTTPException:

            raise

        except Exception:

            LOGGER.exception(
                "Image processing failed"
            )

            raise HTTPException(
                status_code=500,
                detail=(
                    "Image processing failed. "
                    "Check the server terminal."
                )
            )

        finally:

            lock.release()

    @app.post("/api/predict")
    def predict(
        request: Request,
        file: UploadFile = File(...),
        model: str = BASELINE
    ):

        return process_image(
            request,
            file,
            explain=False,
            model=model
        )

    @app.post("/api/explain")
    def explain(
        request: Request,
        file: UploadFile = File(...),
        model: str = BASELINE
    ):

        return process_image(
            request,
            file,
            explain=True,
            model=model
        )

    frontend_directory = ROOT / "frontend"

    app.mount(
        "/app",
        StaticFiles(
            directory=str(frontend_directory),
            html=True
        ),
        name="frontend"
    )

    return app


app = create_app()