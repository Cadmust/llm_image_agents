"""
Example usage of the Image Text Recognizer
This script demonstrates how to use the model for text recognition from images.
"""

from image_text_recognizer import ImageTextRecognizer, SimpleOCR, create_recognizer
from PIL import Image, ImageDraw, ImageFont
import os


def create_sample_image(text: str = "Hello World!", filename: str = "sample.png"):
    """
    Create a sample image with text for testing.

    Args:
        text: Text to write on the image
        filename: Output filename
    """
    # Create a white image
    img = Image.new('RGB', (400, 100), color='white')
    draw = ImageDraw.Draw(img)

    # Add text
    try:
        # Try to use a nicer font
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 36)
    except:
        # Fall back to default font
        font = ImageFont.load_default()

    # Draw text in black
    draw.text((20, 30), text, fill='black', font=font)

    # Save image
    img.save(filename)
    print(f"Sample image created: {filename}")
    return filename


def example_single_image():
    """Example: Recognize text from a single image."""
    print("\n" + "=" * 60)
    print("EXAMPLE 1: Single Image Text Recognition")
    print("=" * 60)

    # Create a sample image
    image_path = create_sample_image("Sample Text 123")

    # Initialize the recognizer with printed text model
    recognizer = ImageTextRecognizer(model_name="microsoft/trocr-base-printed")

    # Recognize text
    print(f"\nRecognizing text from: {image_path}")
    recognized_text = recognizer.recognize_text(image_path)

    print(f"Recognized Text: '{recognized_text}'")

    # Clean up
    if os.path.exists(image_path):
        os.remove(image_path)


def example_batch_processing():
    """Example: Recognize text from multiple images in batch."""
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Batch Processing Multiple Images")
    print("=" * 60)

    # Create multiple sample images
    texts = ["First Image", "Second Image", "Third Image"]
    image_paths = []

    for i, text in enumerate(texts):
        img_path = create_sample_image(text, f"sample_{i}.png")
        image_paths.append(img_path)

    # Initialize recognizer
    recognizer = ImageTextRecognizer(model_name="microsoft/trocr-base-printed")

    # Recognize text from all images
    print(f"\nProcessing {len(image_paths)} images...")
    recognized_texts = recognizer.recognize_batch(image_paths)

    # Display results
    print("\nResults:")
    for i, (img_path, text) in enumerate(zip(image_paths, recognized_texts)):
        print(f"  Image {i+1} ({img_path}): '{text}'")

    # Clean up
    for img_path in image_paths:
        if os.path.exists(img_path):
            os.remove(img_path)


def example_handwritten_vs_printed():
    """Example: Compare handwritten vs printed text models."""
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Different Model Types")
    print("=" * 60)

    # Create sample image
    image_path = create_sample_image("Testing Models")

    # Test with printed text model
    print("\nUsing PRINTED text model:")
    recognizer_printed = ImageTextRecognizer(
        model_name="microsoft/trocr-base-printed"
    )
    text_printed = recognizer_printed(image_path)
    print(f"  Result: '{text_printed}'")

    # Test with handwritten text model
    print("\nUsing HANDWRITTEN text model:")
    recognizer_handwritten = ImageTextRecognizer(
        model_name="microsoft/trocr-base-handwritten"
    )
    text_handwritten = recognizer_handwritten(image_path)
    print(f"  Result: '{text_handwritten}'")

    # Clean up
    if os.path.exists(image_path):
        os.remove(image_path)


def example_with_pil_image():
    """Example: Use PIL Image object directly instead of file path."""
    print("\n" + "=" * 60)
    print("EXAMPLE 4: Using PIL Image Object")
    print("=" * 60)

    # Create image in memory
    img = Image.new('RGB', (300, 80), color='white')
    draw = ImageDraw.Draw(img)
    draw.text((20, 25), "PIL Image Test", fill='black')

    # Initialize recognizer
    recognizer = create_recognizer(model_type="transformer")

    # Recognize text directly from PIL Image
    print("\nRecognizing text from PIL Image object...")
    recognized_text = recognizer(img)
    print(f"Recognized Text: '{recognized_text}'")


def example_simple_ocr():
    """Example: Use simple Tesseract OCR as fallback."""
    print("\n" + "=" * 60)
    print("EXAMPLE 5: Simple OCR (Tesseract) - Fallback Method")
    print("=" * 60)

    try:
        # Create sample image
        image_path = create_sample_image("Simple OCR Test")

        # Use simple OCR
        simple_ocr = SimpleOCR()

        print(f"\nRecognizing text with Tesseract OCR...")
        recognized_text = simple_ocr(image_path)
        print(f"Recognized Text: '{recognized_text}'")

        # Clean up
        if os.path.exists(image_path):
            os.remove(image_path)

    except ImportError:
        print("\nTesseract OCR not available. Install with:")
        print("  pip install pytesseract")
        print("  And install system Tesseract: sudo apt-get install tesseract-ocr")


def main():
    """Run all examples."""
    print("\n" + "=" * 60)
    print("IMAGE TEXT RECOGNITION - EXAMPLES")
    print("=" * 60)

    try:
        # Run examples
        example_single_image()
        example_batch_processing()
        example_handwritten_vs_printed()
        example_with_pil_image()
        example_simple_ocr()

        print("\n" + "=" * 60)
        print("All examples completed!")
        print("=" * 60)

    except Exception as e:
        print(f"\nError running examples: {e}")
        print("\nMake sure you have installed all dependencies:")
        print("  pip install -r requirements.txt")


if __name__ == "__main__":
    main()
