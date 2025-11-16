# LLM Image Text Recognition

A simple and easy-to-use image text recognition system using transformer-based LLM models. This project provides OCR (Optical Character Recognition) capabilities using state-of-the-art deep learning models.

## Features

- **Transformer-based OCR**: Uses Microsoft's TrOCR models for accurate text recognition
- **Multiple Model Support**: Supports both printed and handwritten text recognition
- **Batch Processing**: Process multiple images efficiently
- **Easy to Use**: Simple API with minimal setup required
- **Fallback Option**: Includes traditional Tesseract OCR as a lightweight alternative
- **GPU Support**: Automatically uses GPU if available for faster processing

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd llm_image_agents
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. (Optional) Install Tesseract for fallback OCR

For Ubuntu/Debian:
```bash
sudo apt-get install tesseract-ocr
```

For macOS:
```bash
brew install tesseract
```

## Quick Start

### Command Line Usage

Recognize text from an image using the demo script:

```bash
# Using printed text model (default)
python demo.py path/to/your/image.jpg

# Using handwritten text model
python demo.py path/to/your/image.jpg --model handwritten

# Using simple Tesseract OCR
python demo.py path/to/your/image.jpg --model simple
```

### Python API Usage

#### Basic Example

```python
from image_text_recognizer import ImageTextRecognizer

# Initialize the recognizer
recognizer = ImageTextRecognizer(model_name="microsoft/trocr-base-printed")

# Recognize text from an image
text = recognizer.recognize_text("path/to/image.jpg")
print(f"Recognized: {text}")
```

#### Batch Processing

```python
from image_text_recognizer import ImageTextRecognizer

# Initialize recognizer
recognizer = ImageTextRecognizer()

# Process multiple images
image_paths = ["image1.jpg", "image2.jpg", "image3.jpg"]
texts = recognizer.recognize_batch(image_paths)

for img, text in zip(image_paths, texts):
    print(f"{img}: {text}")
```

#### Using PIL Images

```python
from PIL import Image
from image_text_recognizer import ImageTextRecognizer

# Load image
image = Image.open("path/to/image.jpg")

# Recognize text
recognizer = ImageTextRecognizer()
text = recognizer(image)  # Can call recognizer directly
print(f"Text: {text}")
```

## Available Models

The system supports several pre-trained models:

### Transformer Models (TrOCR)

- **microsoft/trocr-base-printed**: Base model for printed text (recommended for most use cases)
- **microsoft/trocr-base-handwritten**: Base model for handwritten text
- **microsoft/trocr-large-printed**: Larger, more accurate model for printed text
- **microsoft/trocr-large-handwritten**: Larger, more accurate model for handwritten text

### Simple OCR

- **Tesseract**: Traditional OCR engine (requires separate installation)

## Examples

Run the comprehensive examples:

```bash
python example_usage.py
```

This will run several examples demonstrating:
1. Single image recognition
2. Batch processing
3. Different model types
4. Using PIL images
5. Simple OCR fallback

## API Reference

### ImageTextRecognizer

Main class for transformer-based text recognition.

#### Constructor

```python
ImageTextRecognizer(model_name: str = "microsoft/trocr-base-handwritten")
```

**Parameters:**
- `model_name` (str): Name of the pre-trained model to use

#### Methods

**recognize_text(image_path, max_length=64)**

Recognize text from a single image.

- `image_path`: Path to image file or PIL Image object
- `max_length`: Maximum length of generated text
- Returns: String of recognized text

**recognize_batch(image_paths, max_length=64)**

Recognize text from multiple images in batch.

- `image_paths`: List of image paths or PIL Image objects
- `max_length`: Maximum length of generated text
- Returns: List of recognized texts

### SimpleOCR

Fallback OCR using Tesseract.

#### Methods

**recognize_text(image_path)**

Recognize text using Tesseract OCR.

- `image_path`: Path to image file or PIL Image object
- Returns: String of recognized text

### Factory Function

**create_recognizer(model_type="transformer", model_name=None)**

Factory function to create a text recognizer.

- `model_type`: Either "transformer" or "simple"
- `model_name`: Specific model name (only for transformer type)
- Returns: Text recognizer instance

## How It Works

### Transformer-based Approach (TrOCR)

1. **Vision Encoder**: The image is processed by a vision transformer (similar to ViT) that extracts visual features
2. **Text Decoder**: A language model decoder (similar to GPT) generates text based on the visual features
3. **End-to-End**: The model is trained end-to-end on image-text pairs

This approach leverages the power of transformer models and pre-training on large datasets to achieve high accuracy.

### Architecture

```
Input Image → Vision Encoder (ViT) → Visual Features → Text Decoder (GPT) → Output Text
```

## Performance Considerations

- **GPU Recommended**: Transformer models run much faster on GPU
- **Model Size**: Base models (~300MB), Large models (~1.3GB)
- **Speed**:
  - GPU: ~0.1-0.5 seconds per image (base model)
  - CPU: ~2-5 seconds per image (base model)
- **Accuracy**: Transformer models generally outperform traditional OCR on complex text

## Troubleshooting

### Issue: Model downloads slowly

**Solution**: Models are downloaded from Hugging Face on first use. Subsequent runs will use cached models.

### Issue: Out of memory error

**Solution**: Use base models instead of large models, or reduce batch size.

### Issue: Poor recognition quality

**Solutions**:
- Ensure you're using the correct model type (printed vs handwritten)
- Try preprocessing the image (resize, enhance contrast)
- Use a larger model variant
- Increase `max_length` parameter if text is cut off

### Issue: Tesseract not found

**Solution**: Install Tesseract OCR system package as shown in installation section.

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.30+
- Pillow 9.5+
- See `requirements.txt` for complete list

## License

This project uses pre-trained models from Microsoft and Hugging Face. Please refer to their respective licenses.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- Microsoft Research for TrOCR models
- Hugging Face for the transformers library
- Tesseract OCR project

## Citation

If you use TrOCR in your research, please cite:

```bibtex
@article{li2021trocr,
  title={TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models},
  author={Li, Minghao and Lv, Tengchao and Chen, Jingye and Cui, Lei and Lu, Yijuan and Florencio, Dinei and Zhang, Cha and Li, Zhoujun and Wei, Furu},
  journal={arXiv preprint arXiv:2109.10282},
  year={2021}
}
```

## Contact

For questions or issues, please open an issue on GitHub.
