"use strict";

const $ = (id) => document.getElementById(id);

const MAX_FILE_SIZE = 25 * 1024 * 1024;

const ALLOWED_TYPES = [
    "image/jpeg",
    "image/png",
    "image/webp"
];

let selectedFile = null;
let previewUrl = null;
let lastResult = null;
let isBusy = false;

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

});


// Backend connection

async function checkBackend() {

    const status = $("connection-status");

    try {

        const response = await fetch(
            "/api/health",
            { cache: "no-store" }
        );

        if (!response.ok) {
            throw new Error("Backend unavailable");
        }

        const result = await response.json();

        if (result.model_ready !== true) {
            throw new Error("Model not ready");
        }

        status.className =
            "connection-status online";

        $("connection-text").textContent =
            "Model ready";

    } catch (error) {

        status.className =
            "connection-status offline";

        $("connection-text").textContent =
            "Backend offline";

    }
}


// File size formatting

function formatFileSize(bytes) {

    if (bytes >= 1024 * 1024) {

        return (
            bytes / (1024 * 1024)
        ).toFixed(2) + " MiB";

    }

    return (
        bytes / 1024
    ).toFixed(2) + " KiB";
}


// Error messages

function showError(message) {

    const element = $("error-message");

    element.textContent = message;
    element.hidden = false;

}

function hideError() {

    $("error-message").hidden = true;
    $("error-message").textContent = "";

}


// Button states

function updateButtons() {

    $("predict-button").disabled =
        !selectedFile || isBusy;

    $("explain-button").disabled =
        !selectedFile || isBusy
        || $("model-select").value !== BASELINE_MODEL;

    $("model-select").disabled = isBusy;

    $("browse-button").disabled =
        isBusy;

    $("clear-button").disabled =
        isBusy;

    $("file-input").disabled =
        isBusy;

}


// Reset result state

function resetResults() {

    lastResult = null;

    $("result-content").hidden = true;

    $("result-placeholder").hidden = false;

    $("explanation-panel").hidden = true;

    $("explanation-image").removeAttribute(
        "src"
    );

}


// Clear selected image

function clearSelection() {

    if (isBusy) {
        return;
    }

    selectedFile = null;

    if (previewUrl) {

        URL.revokeObjectURL(previewUrl);

        previewUrl = null;

    }

    $("file-input").value = "";

    $("image-preview").removeAttribute(
        "src"
    );

    $("image-preview").hidden = true;

    $("upload-placeholder").hidden = false;

    $("file-information").hidden = true;

    resetResults();

    hideError();

    updateButtons();

}


// Validate and display selected image

function selectFile(file) {

    if (isBusy || !file) {
        return;
    }

    clearSelection();

    const validExtension =
        /\.(jpe?g|png|webp)$/i.test(
            file.name
        );

    if (
        !ALLOWED_TYPES.includes(file.type)
        && !validExtension
    ) {

        showError(
            "Unsupported file format. "
            + "Please select JPEG, PNG or WebP."
        );

        return;

    }

    if (file.size === 0) {

        showError(
            "The selected file is empty."
        );

        return;

    }

    if (file.size > MAX_FILE_SIZE) {

        showError(
            "Image exceeds the maximum "
            + "file size of 25 MiB."
        );

        return;

    }

    selectedFile = file;

    previewUrl = URL.createObjectURL(file);

    $("image-preview").src = previewUrl;

    $("image-preview").hidden = false;

    $("upload-placeholder").hidden = true;

    $("file-information").hidden = false;

    $("file-name").textContent = file.name;

    $("file-size").textContent =
        formatFileSize(file.size);

    updateButtons();

}


// Upload controls

$("browse-button").addEventListener(
    "click",
    () => $("file-input").click()
);

$("file-input").addEventListener(
    "change",
    (event) => {

        selectFile(
            event.target.files[0]
        );

    }
);

$("clear-button").addEventListener(
    "click",
    clearSelection
);


// Drag and drop

const dropZone = $("drop-zone");

dropZone.addEventListener(
    "dragover",
    (event) => {

        event.preventDefault();

        if (!isBusy) {

            dropZone.classList.add(
                "dragging"
            );

        }

    }
);

dropZone.addEventListener(
    "dragleave",
    () => {

        dropZone.classList.remove(
            "dragging"
        );

    }
);

dropZone.addEventListener(
    "drop",
    (event) => {

        event.preventDefault();

        dropZone.classList.remove(
            "dragging"
        );

        if (isBusy) {
            return;
        }

        const files =
            event.dataTransfer.files;

        if (files.length !== 1) {

            showError(
                "Please upload one image at a time."
            );

            return;

        }

        selectFile(files[0]);

    }
);

$("image-preview").addEventListener(
    "error",
    () => {

        $("image-preview").hidden = true;

        $("upload-placeholder").hidden = false;

        if (selectedFile) {

            showError(
                "Image preview could not be displayed. "
                + "The backend will validate the file."
            );

        }

    }
);


// Render API results

function renderResult(result) {

    const score = Number(
        result.anomaly_score
    );

    const threshold = Number(
        result.threshold
    );

    if (
        !Number.isFinite(score)
        || !Number.isFinite(threshold)
    ) {

        throw new Error(
            "The server returned an invalid score."
        );

    }

    lastResult = result;

    $("result-placeholder").hidden = true;

    $("result-content").hidden = false;

    $("prediction-text").textContent =
        result.prediction_label === 1
        ? "Anomaly detected"
        : "No anomaly detected";

    $("active-model").textContent =
        "Model: " + (result.model_name || "Original fusion");

    $("prediction-box").className =
        "prediction-box "
        + (
            result.prediction_label === 1
            ? "synthetic"
            : "authentic"
        );

    $("anomaly-score").textContent =
        score.toFixed(6);

    $("threshold-score").textContent =
        threshold.toFixed(6);

    $("threshold-margin").textContent =
        (score - threshold).toFixed(6);

    $("processing-time").textContent =
        Number(
            result.processing_time_seconds
        ).toFixed(2) + " s";

    let minimum = 0;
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

    $("scale-max").textContent = maximum.toPrecision(4);

    $("score-marker").style.left =
        (scorePosition * 100) + "%";

    $("threshold-marker").style.left =
        (thresholdPosition * 100) + "%";

    $("result-filename").textContent =
        result.image.filename;

    $("result-format").textContent =
        result.image.format;

    $("result-resolution").textContent =
        result.image.width
        + " × "
        + result.image.height
        + " px";

    $("result-size").textContent =
        formatFileSize(
            result.image.file_size_bytes
        );

    $("disclaimer").textContent =
        result.disclaimer;

    if (
        result.explanation_image_base64
        && result.explanation_image_media_type
            === "image/png"
    ) {

        $("explanation-image").src =
            "data:image/png;base64,"
            + result.explanation_image_base64;

        $("explanation-panel").hidden =
            false;

    } else {

        $("explanation-panel").hidden = true;

        $("explanation-image").removeAttribute(
            "src"
        );

    }

}


// Convert API errors to user-friendly messages

function getErrorMessage(result, status) {

    if (
        result
        && typeof result.detail === "string"
    ) {

        return result.detail;

    }

    if (status === 422) {

        return (
            "Invalid image or missing file. "
            + "Please select a supported image."
        );

    }

    if (status === 503) {

        return (
            "The model is unavailable or busy. "
            + "Please try again."
        );

    }

    return (
        "Image analysis failed. "
        + "Please try again."
    );

}


// Call the prediction or explanation API

async function analyzeImage(
    withExplanation
) {

    if (!selectedFile || isBusy) {
        return;
    }

    isBusy = true;

    hideError();

    resetResults();

    updateButtons();

    $("loading-state").hidden = false;

    $("loading-message").textContent =
        withExplanation
        ? "Analyzing image and generating forensic explanations..."
        : "Analyzing image...";

    const formData = new FormData();

    formData.append(
        "file",
        selectedFile
    );

    const route = withExplanation
        ? "/api/explain"
        : "/api/predict";

    const endpoint = route + "?model="
        + encodeURIComponent($("model-select").value);

    try {

        const response = await fetch(
            endpoint,
            {
                method: "POST",
                body: formData
            }
        );

        const result = await response.json()
            .catch(() => null);

        if (!response.ok) {

            throw new Error(
                getErrorMessage(
                    result,
                    response.status
                )
            );

        }

        if (!result) {

            throw new Error(
                "The server returned an empty response."
            );

        }

        renderResult(result);

        if (window.innerWidth <= 680) {

            $("results-panel").scrollIntoView({
                behavior: "smooth",
                block: "start"
            });

        }

    } catch (error) {

        resetResults();

        showError(
            error instanceof TypeError
            ? "Unable to connect to the backend. "
              + "Make sure the server is running."
            : error.message
        );

    } finally {

        isBusy = false;

        $("loading-state").hidden = true;

        updateButtons();

        checkBackend();

    }

}

$("predict-button").addEventListener(
    "click",
    () => analyzeImage(false)
);

$("explain-button").addEventListener(
    "click",
    () => analyzeImage(true)
);


// Download JSON analysis report

$("download-report").addEventListener(
    "click",
    () => {

        if (!lastResult) {
            return;
        }

        const report = {
            ...lastResult
        };

        delete report.explanation_image_base64;

        const blob = new Blob(
            [JSON.stringify(report, null, 4)],
            {
                type: "application/json"
            }
        );

        const url =
            URL.createObjectURL(blob);

        const link =
            document.createElement("a");

        link.href = url;

        link.download =
            "verivision_analysis_report.json";

        document.body.appendChild(link);

        link.click();

        link.remove();

        setTimeout(
            () => URL.revokeObjectURL(url),
            2000
        );

    }
);


// Download forensic dashboard

$("download-heatmap").addEventListener(
    "click",
    () => {

        if (
            !lastResult
            || !lastResult.explanation_image_base64
        ) {

            return;

        }

        const link =
            document.createElement("a");

        link.href =
            "data:image/png;base64,"
            + lastResult.explanation_image_base64;

        link.download =
            "verivision_forensic_dashboard.png";

        document.body.appendChild(link);

        link.click();

        link.remove();

    }
);


// Initial state

loadModels();

updateButtons();

checkBackend();

setInterval(
    checkBackend,
    20000
);