"""
Simple LLM-based Image Text Recognition Model
Uses transformer-based models for OCR (Optical Character Recognition)
"""

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from typing import Union, List
import warnings

warnings.filterwarnings('ignore')


class ImageTextRecognizer:
    """
    A simple image text recognition model using transformer-based architecture.
    This uses Microsoft's TrOCR model which combines a vision encoder and text decoder.
    """

    def __init__(self, model_name: str = "microsoft/trocr-base-handwritten"):
        """
        Initialize the image text recognizer.

        Args:
            model_name (str): The pretrained model to use. Options:
                - "microsoft/trocr-base-handwritten" (default): For handwritten text
                - "microsoft/trocr-base-printed": For printed text
                - "microsoft/trocr-large-handwritten": Larger model for handwritten text
                - "microsoft/trocr-large-printed": Larger model for printed text
        """
        print(f"Loading model: {model_name}...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")

        # Load the processor and model
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        print("Model loaded successfully!")

    def recognize_text(self, image_path: Union[str, Image.Image],
                       max_length: int = 64) -> str:
        """
        Recognize text from a single image.

        Args:
            image_path: Path to image file or PIL Image object
            max_length: Maximum length of generated text

        Returns:
            str: Recognized text from the image
        """
        # Load image
        if isinstance(image_path, str):
            image = Image.open(image_path).convert("RGB")
        else:
            image = image_path.convert("RGB")

        # Process image
        pixel_values = self.processor(image, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(self.device)

        # Generate text
        with torch.no_grad():
            generated_ids = self.model.generate(
                pixel_values,
                max_length=max_length
            )

        # Decode the generated text
        generated_text = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0]

        return generated_text

    def recognize_batch(self, image_paths: List[Union[str, Image.Image]],
                       max_length: int = 64) -> List[str]:
        """
        Recognize text from multiple images in batch.

        Args:
            image_paths: List of image paths or PIL Image objects
            max_length: Maximum length of generated text

        Returns:
            List[str]: List of recognized texts
        """
        # Load all images
        images = []
        for img_path in image_paths:
            if isinstance(img_path, str):
                img = Image.open(img_path).convert("RGB")
            else:
                img = img_path.convert("RGB")
            images.append(img)

        # Process all images
        pixel_values = self.processor(images, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(self.device)

        # Generate text for all images
        with torch.no_grad():
            generated_ids = self.model.generate(
                pixel_values,
                max_length=max_length
            )

        # Decode all generated texts
        generated_texts = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )

        return generated_texts

    def __call__(self, image_path: Union[str, Image.Image],
                 max_length: int = 64) -> str:
        """
        Allow the model to be called directly.
        """
        return self.recognize_text(image_path, max_length)


class SimpleOCR:
    """
    A fallback simple OCR using traditional methods (pytesseract).
    Useful for comparison or when transformer models are too heavy.
    """

    def __init__(self):
        """Initialize simple OCR using Tesseract."""
        try:
            import pytesseract
            self.pytesseract = pytesseract
            print("Tesseract OCR initialized!")
        except ImportError:
            raise ImportError(
                "pytesseract is required for SimpleOCR. "
                "Install it with: pip install pytesseract"
            )

    def recognize_text(self, image_path: Union[str, Image.Image]) -> str:
        """
        Recognize text using Tesseract OCR.

        Args:
            image_path: Path to image file or PIL Image object

        Returns:
            str: Recognized text from the image
        """
        if isinstance(image_path, str):
            image = Image.open(image_path)
        else:
            image = image_path

        # Use pytesseract to extract text
        text = self.pytesseract.image_to_string(image)
        return text.strip()

    def __call__(self, image_path: Union[str, Image.Image]) -> str:
        """Allow the model to be called directly."""
        return self.recognize_text(image_path)


def create_recognizer(model_type: str = "transformer",
                     model_name: str = None) -> Union[ImageTextRecognizer, SimpleOCR]:
    """
    Factory function to create a text recognizer.

    Args:
        model_type: Either "transformer" or "simple"
        model_name: Specific model name (only for transformer type)

    Returns:
        Text recognizer instance
    """
    if model_type == "transformer":
        if model_name is None:
            model_name = "microsoft/trocr-base-printed"
        return ImageTextRecognizer(model_name)
    elif model_type == "simple":
        return SimpleOCR()
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


if __name__ == "__main__":
    # Example usage
    print("=" * 50)
    print("Image Text Recognition Model - Example")
    print("=" * 50)

    # Create recognizer
    recognizer = create_recognizer(model_type="transformer")

    print("\nModel ready! You can now use it to recognize text from images.")
    print("\nExample usage:")
    print('  text = recognizer.recognize_text("path/to/your/image.jpg")')
    print('  print(f"Recognized text: {text}")')
