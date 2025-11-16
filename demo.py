"""
Quick demo script for Image Text Recognition
Run this to quickly test the model with your own images.
"""

import sys
import argparse
from image_text_recognizer import create_recognizer
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Recognize text from images using LLM-based OCR"
    )
    parser.add_argument(
        "image_path",
        type=str,
        help="Path to the image file"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="printed",
        choices=["printed", "handwritten", "simple"],
        help="Model type to use (default: printed)"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=64,
        help="Maximum length of recognized text (default: 64)"
    )

    args = parser.parse_args()

    # Check if image exists
    image_path = Path(args.image_path)
    if not image_path.exists():
        print(f"Error: Image file not found: {args.image_path}")
        sys.exit(1)

    # Select model
    if args.model == "simple":
        print("Using Simple OCR (Tesseract)...")
        recognizer = create_recognizer(model_type="simple")
        text = recognizer(str(image_path))
    else:
        model_map = {
            "printed": "microsoft/trocr-base-printed",
            "handwritten": "microsoft/trocr-base-handwritten"
        }
        model_name = model_map[args.model]

        print(f"Using Transformer Model: {model_name}...")
        recognizer = create_recognizer(
            model_type="transformer",
            model_name=model_name
        )
        text = recognizer(str(image_path), max_length=args.max_length)

    # Display result
    print("\n" + "=" * 60)
    print("RECOGNIZED TEXT:")
    print("=" * 60)
    print(text)
    print("=" * 60)


if __name__ == "__main__":
    main()
