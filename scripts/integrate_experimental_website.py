
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def replace_once(text, old, new):

    if text.count(old) != 1:
        raise RuntimeError(
            f"Expected exactly one match: {old[:100]}"
        )

    return text.replace(old, new, 1)


def update_backend(text):

    text = replace_once(
        text,
        "ROOT = Path(__file__)",
        """from backend.experimental_service import (
    ExperimentalService,
    MODEL_NAMES,
    BASELINE,
    DISCLAIMER as RESEARCH_DISCLAIMER,
)


ROOT = Path(__file__)"""
    )

    text = replace_once(
        text,
        "        app.state.inference_lock = (",
        """        app.state.experimental_service = (
            ExperimentalService(predictor)
        )

        app.state.inference_lock = ("""
    )

    text = replace_once(
        text,
        "    def process_image(",
        """    @app.get("/api/models")
    def available_models(request: Request):

        return {
            "models": (
                request.app.state.experimental_service
                .available_models()
            ),
            "default": BASELINE,
        }

    def process_image("""
    )

    text = replace_once(
        text,
        "        explain=False\n    ):",
        "        explain=False,\n        model=BASELINE\n    ):"
    )

    text = replace_once(
        text,
        "        service = request.app.state.service",
        """        if model not in MODEL_NAMES:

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

        service = request.app.state.service"""
    )

    text = replace_once(
        text,
        """                    return service.explain(
                        path,
                        metadata,
                        directory / "explanation"
                    )""",
        """                    result = service.explain(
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

                    return result"""
    )

    text = replace_once(
        text,
        """                return service.predict(
                    path,
                    metadata
                )""",
        """                if model != BASELINE:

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

                return result"""
    )

    for explain in ["False", "True"]:

        old = f"""        file: UploadFile = File(...)
    ):

        return process_image(
            request,
            file,
            explain={explain}
        )"""

        new = f"""        file: UploadFile = File(...),
        model: str = BASELINE
    ):

        return process_image(
            request,
            file,
            explain={explain},
            model=model
        )"""

        text = replace_once(text, old, new)

    return text


def update_html(text):

    text = replace_once(
        text,
        '                <div class="actions">',
        """                <div class="model-selection">

                    <label for="model-select">
                        Detection model
                    </label>

                    <select id="model-select">
                        <option value="original_fusion">
                            Original Isolation Forest Fusion
                        </option>
                    </select>

                    <p id="model-description" class="note">
                        Original research baseline.
                    </p>

                </div>

                <div class="actions">"""
    )

    text = replace_once(
        text,
        '                    <div class="metrics-grid">',
        """                    <p id="active-model"
                       class="note"></p>

                    <div class="metrics-grid">"""
    )

    text = replace_once(
        text,
        """                            <span>0.0</span>
                            <span>0.5</span>
                            <span>1.0</span>""",
        """                            <span id="scale-min">0.0</span>
                            <span id="scale-mid">0.5</span>
                            <span id="scale-max">1.0</span>"""
    )

    text = replace_once(
        text,
        '            <p class="research-note">',
        """            <h3>Extended model investigation</h3>

            <div class="research-stats">
                <div>
                    <strong>15</strong>
                    <span>Models compared in final pilot</span>
                </div>
                <div>
                    <strong>90.47%</strong>
                    <span>KNN semantic benchmark ROC-AUC</span>
                </div>
                <div>
                    <strong>0%</strong>
                    <span>Final pilot AI recall</span>
                </div>
            </div>

            <p class="research-note">
                KNN semantic achieved 60.60% balanced
                accuracy, 22.70% AI recall and 1.50%
                false positive rate on the reused
                COCO/Synthbuster benchmark.
                The final pilot included 10 authentic
                and 4 AI-generated source images,
                each tested in original and WhatsApp form.
                All 15 compared models missed the AI images.
                The alternative models have not undergone
                fresh independent validation.
            </p>

            <p class="disclaimer">
                Academic research prototype only.
                No evaluated detector is approved for
                reliable real-world deployment.
                Anomaly scores are not proof of authenticity.
            </p>

            <p class="research-note">"""
    )

    return text


def update_javascript(text):

    text = replace_once(
        text,
        "let isBusy = false;",
        """let isBusy = false;

const BASELINE_MODEL = "original_fusion";

async function loadModels() {

    try {

        const response = await fetch("/api/models");

        if (!response.ok) {
            throw new Error("Model list unavailable");
        }

        const data = await response.json();

        const select = $("model-select");

        select.replaceChildren();

        for (const model of data.models) {

            const option = document.createElement("option");

            option.value = model.id;

            option.textContent = model.name
                + (model.available ? "" : " (Unavailable)");

            option.disabled = !model.available;

            select.appendChild(option);

        }

        select.value = BASELINE_MODEL;

        updateModelDescription();

    } catch (error) {

        $("model-description").textContent =
            "Experimental model list unavailable.";

    }

}

function updateModelDescription() {

    const baseline =
        $("model-select").value === BASELINE_MODEL;

    $("model-description").textContent = baseline
        ? "Original research baseline. Forensic explanation available."
        : "Experimental detector. Prediction only; no forensic explanation.";

    updateButtons();

}

$("model-select").addEventListener("change", () => {

    resetResults();

    hideError();

    updateModelDescription();

});"""
    )

    text = replace_once(
        text,
        """    $("explain-button").disabled =
        !selectedFile || isBusy;""",
        """    $("explain-button").disabled =
        !selectedFile || isBusy
        || $("model-select").value !== BASELINE_MODEL;

    $("model-select").disabled = isBusy;"""
    )

    text = replace_once(
        text,
        "        result.prediction;",
        """        result.prediction_label === 1
        ? "Anomaly detected"
        : "No anomaly detected";

    $("active-model").textContent =
        "Model: " + (result.model_name || "Original fusion");"""
    )

    text = replace_once(
        text,
        """    const scorePosition =
        Math.max(0, Math.min(1, score));

    const thresholdPosition =
        Math.max(0, Math.min(1, threshold));""",
        """    let minimum = 0;
    let maximum = 1;

    if (result.experimental) {

        const lower = Math.min(0, score, threshold);
        const upper = Math.max(0, score, threshold);

        const padding = Math.max(
            (upper - lower) * 0.1,
            0.000001
        );

        minimum = lower - padding;
        maximum = upper + padding;

    }

    const range = maximum - minimum;

    const scorePosition =
        Math.max(0, Math.min(
            1, (score - minimum) / range
        ));

    const thresholdPosition =
        Math.max(0, Math.min(
            1, (threshold - minimum) / range
        ));

    $("scale-min").textContent = minimum.toPrecision(4);

    $("scale-mid").textContent =
        ((minimum + maximum) / 2).toPrecision(4);

    $("scale-max").textContent = maximum.toPrecision(4);"""
    )

    text = replace_once(
        text,
        """    const endpoint = withExplanation
        ? "/api/explain"
        : "/api/predict";""",
        """    const route = withExplanation
        ? "/api/explain"
        : "/api/predict";

    const endpoint = route + "?model="
        + encodeURIComponent($("model-select").value);"""
    )

    text = replace_once(
        text,
        """// Initial state

updateButtons();""",
        """// Initial state

loadModels();

updateButtons();"""
    )

    return text


def main():

    files = {
        ROOT / "backend/app.py": update_backend,
        ROOT / "frontend/index.html": update_html,
        ROOT / "frontend/js/app.js": update_javascript,
    }

    updates = {}

    # Prepare every update before writing any file.

    for path, updater in files.items():

        original = path.read_text(encoding="utf-8")

        updates[path] = updater(original)

    css_path = ROOT / "frontend/css/style.css"

    css = css_path.read_text(encoding="utf-8")

    marker = "/* Module 22 model selection */"

    if marker in css:
        raise RuntimeError("CSS already updated")

    updates[css_path] = css + """

/* Module 22 model selection */

.model-selection {
    margin: 20px 0;
}

.model-selection label {
    display: block;
    font-weight: 600;
    margin-bottom: 8px;
}

.model-selection select {
    width: 100%;
    padding: 12px;
    border-radius: 8px;
    background: #142238;
    color: #f1f5f9;
    border: 1px solid #475569;
    font-size: 14px;
}

.model-selection select:disabled {
    opacity: 0.6;
}

.model-selection .note {
    margin-top: 8px;
}

#active-model {
    margin: 12px 0;
}
"""

    compile(
        updates[ROOT / "backend/app.py"],
        "backend/app.py",
        "exec"
    )

    for path, content in updates.items():

        path.write_text(content, encoding="utf-8")

        print(f"[PASS] Updated {path.relative_to(ROOT)}")

    print("WEBSITE INTEGRATION COMPLETED")


if __name__ == "__main__":
    main()
