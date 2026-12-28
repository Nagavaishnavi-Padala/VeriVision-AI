from pathlib import Path

import pandas as pd

from PIL import Image, ImageOps, ImageDraw


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "artifacts/dataset_expansion/openimages_review"


def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        ROOT /
        "data/optimization/splits/expanded_v2_manifest.csv"
    )

    df = df[
        (df["source"] == "Open Images")
        & (df["augmentation"] == "original")
    ].reset_index(drop=True)

    columns = 8
    rows = 8

    cell_width = 160
    cell_height = 145

    per_page = columns * rows

    for start in range(0, len(df), per_page):

        sheet = Image.new(
            "RGB",
            (
                columns * cell_width,
                rows * cell_height
            ),
            "white"
        )

        draw = ImageDraw.Draw(sheet)

        batch = df.iloc[start:start + per_page]

        for index, row in enumerate(
            batch.itertuples(index=False)
        ):

            path = ROOT / row.image_path

            with Image.open(path) as original:

                image = ImageOps.exif_transpose(
                    original
                ).convert("RGB")

                image.thumbnail((150, 115))

            x = (index % columns) * cell_width
            y = (index // columns) * cell_height

            sheet.paste(
                image,
                (
                    x + (cell_width - image.width) // 2,
                    y
                )
            )

            draw.text(
                (x + 5, y + 120),
                path.stem,
                fill="black"
            )

        page = start // per_page + 1

        sheet.save(
            OUTPUT / f"review_{page:02d}.jpg",
            quality=90
        )

    print("REVIEW SHEETS CREATED")
    print("Images:", len(df))
    print("Location:", OUTPUT)


if __name__ == "__main__":
    main()