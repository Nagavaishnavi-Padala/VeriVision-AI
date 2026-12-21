import io

from pathlib import Path

from fastapi import HTTPException, UploadFile

from PIL import Image, UnidentifiedImageError


EXTENSIONS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
}


def save_validated_upload(
    file: UploadFile,
    directory: Path,
    upload_config: dict
):

    max_bytes = int(
        upload_config["max_size_mb"]
        * 1024 * 1024
    )

    raw = file.file.read(
        max_bytes + 1
    )

    if len(raw) > max_bytes:

        raise HTTPException(
            status_code=413,
            detail="Image exceeds the maximum upload size."
        )

    if not raw:

        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    try:

        with Image.open(
            io.BytesIO(raw)
        ) as image:

            image_format = image.format

            width, height = image.size

            if image_format not in (
                upload_config["allowed_formats"]
            ):

                raise HTTPException(
                    status_code=415,
                    detail=(
                        "Unsupported image format. "
                        "Use JPEG, PNG or WebP."
                    )
                )

            if getattr(
                image,
                "is_animated",
                False
            ):

                raise HTTPException(
                    status_code=415,
                    detail="Animated images are not supported."
                )

            if min(width, height) < (
                upload_config["min_dimension"]
            ):

                raise HTTPException(
                    status_code=422,
                    detail="Image dimensions are too small."
                )

            if width * height > (
                upload_config["max_pixels"]
            ):

                raise HTTPException(
                    status_code=413,
                    detail="Image resolution is too large."
                )

            image.verify()

        # Reopen and decode to check pixel integrity.
        with Image.open(
            io.BytesIO(raw)
        ) as image:

            image.load()

    except HTTPException:

        raise

    except Image.DecompressionBombError:

        raise HTTPException(
            status_code=413,
            detail="Image resolution is too large."
        )

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )

    # Never use the uploaded filename as a filesystem path.

    destination = directory / (
        "input" + EXTENSIONS[image_format]
    )

    destination.write_bytes(raw)

    original_name = (
        file.filename or "uploaded_image"
    ).replace(
        "\\", "/"
    ).rsplit(
        "/", 1
    )[-1]

    metadata = {
        "filename": original_name,
        "format": image_format,
        "width": width,
        "height": height,
        "file_size_bytes": len(raw),
    }

    return destination, metadata