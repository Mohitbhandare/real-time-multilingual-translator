import cv2
import numpy as np

from pathlib import Path
from PIL import Image, ImageOps


class ImagePreprocessor:

    SUPPORTED_FORMATS = {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".bmp",
        ".tif",
        ".tiff"
    }

    def __init__(self):

        self.output_dir = Path("data/temp")

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    def find_image(
        self,
        input_dir="data/input_image"
    ):

        input_dir = Path(input_dir)

        # Check directory
        if not input_dir.exists():

            raise FileNotFoundError(
                f"Input directory not found: {input_dir}"
            )

        # Find supported images
        image_files = [
            file
            for file in input_dir.iterdir()
            if (
                file.is_file()
                and file.suffix.lower()
                in self.SUPPORTED_FORMATS
            )
        ]

        # No image found
        if not image_files:

            raise FileNotFoundError(
                f"No supported image found in: {input_dir}"
            )

        # Sort files
        image_files.sort()

        # Show detected images
        print("\nImages Found:")

        for image in image_files:

            print(
                f"- {image.name}"
            )

        # Use first image
        selected_image = image_files[0]

        print(
            "\nUsing Image:",
            selected_image
        )

        return str(selected_image)

    def preprocess(
        self,
        image_path
    ):

        print("\nPreprocessing Image...")

        image_path = Path(image_path)

        # Check file exists
        if not image_path.exists():

            raise FileNotFoundError(
                f"Image file not found: {image_path}"
            )

        # Check format
        extension = image_path.suffix.lower()

        if extension not in self.SUPPORTED_FORMATS:

            raise ValueError(
                f"Unsupported image format: {extension}"
            )

        # Open image
        try:

            with Image.open(image_path) as pil_image:

                # Fix mobile image rotation
                pil_image = ImageOps.exif_transpose(
                    pil_image
                )

                # Convert to RGB
                pil_image = pil_image.convert(
                    "RGB"
                )

                # Convert PIL to NumPy
                image = np.array(
                    pil_image
                )

        except Exception as error:

            raise ValueError(
                f"Cannot read image: {image_path}"
            ) from error

        # RGB to BGR
        image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2BGR
        )

        # Get size
        height, width = image.shape[:2]

        print(
            f"Original Image Size: "
            f"{width} x {height}"
        )

        # Resize large images
        max_width = 1800

        if width > max_width:

            scale = max_width / width

            new_width = int(
                width * scale
            )

            new_height = int(
                height * scale
            )

            image = cv2.resize(
                image,
                (
                    new_width,
                    new_height
                ),
                interpolation=cv2.INTER_AREA
            )

            print(
                f"Resized Image: "
                f"{new_width} x {new_height}"
            )

        # Output path
        output_path = (
            self.output_dir
            / "processed_image.png"
        )

        # Save image
        success = cv2.imwrite(
            str(output_path),
            image
        )

        if not success:

            raise RuntimeError(
                "Failed to save processed image"
            )

        print(
            "Processed Image:",
            output_path
        )

        return str(output_path)