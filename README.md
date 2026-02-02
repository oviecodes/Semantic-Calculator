# Semantic Calculator

A high-performance, local semantic similarity engine built in Go. It calculates the similarity between text inputs using a local Transformer model via ONNX Runtime.

## Features

- **Local Inference**: Runs entirely on your machine using ONNX Runtime. No external APIs required.
- **Semantic Embeddings**: Converts text into 384-dimensional vectors using a MiniLM-style model.
- **Cosine Similarity**: Calculates the semantic distance between potential inputs.
- **CLI Interface**: Simple command-line tool for quick testing.

## Prerequisites

- **Go**: Version 1.25+ (or a recent stable version like 1.22+).
- **ONNX Runtime**: You must have the ONNX Runtime shared library installed.
  - The application currently expects the library to be located at `/opt/homebrew/lib/libonnxruntime.dylib` (common location for macOS Homebrew users).
  - **Note**: If your ONNX Runtime library is located elsewhere (or if you are on Linux/Windows), you will need to modify the path in `semantics/semantic_calculator.go` (line 37) or ensure the library is discoverable by the system loader.

## Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd semantic_calculator
   ```

2. **Install dependencies**:
   ```bash
   go mod tidy
   ```

3. **Verify Assets**:
   The project requires model artifacts which should be located in `assets/models/`:
   - `embedding.onnx`
   - `tokenizer.json`

## Usage

Run the main CLI program:

```bash
go run main.go
```

The tool will prompt you to enter two sentences. It will then calculate and display the cosine similarity score.

### Example Interaction

```text
Enter sentence number 1: The sky is blue today.
Enter sentence number 2: It is a sunny day with azure skies.

Calculating semantic similarity
The similarity between both sentences is 0.7845
```

## Architecture

- **Tokenization**: Uses `github.com/sugarme/tokenizer` to process text into sub-word tokens compatible with the model.
- **Inference**: Uses `github.com/yalue/onnxruntime_go` to execute the ONNX graph.
- **Vector Operations**: Implements custom mean pooling and cosine similarity calculations in Go.

## Troubleshooting

**"Problem loading local semantic calculator"**
- Check that the ONNX Runtime library (`libonnxruntime.dylib`, `.so`, or `.dll`) is installed.
- Verify the path in `semantics/semantic_calculator.go` matches your installation.
- Ensure the `assets/models` directory contains both `embedding.onnx` and `tokenizer.json`.
