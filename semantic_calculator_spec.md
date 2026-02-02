# Technical Specification: Semantic Similarity Engine

This document provides a complete implementation specification for building a standalone semantic similarity engine. Following this spec should allow you to build the system without referencing the parent project's source code.

---

## 1. System Overview
The engine must convert raw text into numerical vectors (embeddings) and calculate the "semantic distance" between those vectors using a local Transformer model.

## 2. Technical Constants
| Constant | Value | Description |
| :--- | :--- | :--- |
| `MaxSeqLength` | 128 | The fixed input window for the Transformer. |
| `EmbeddingDim` | 384 | The size of the vector produced by the MiniLM model. |
| `ModelPath` | `assets/models/embedding.onnx` | Path to the ONNX graph. |
| `TokenPath` | `assets/models/tokenizer.json` | Path to the vocabulary/tokenizer config. |

## 3. Core Data Structure
To ensure high performance and low garbage collection pressure, implement a struct that pre-allocates all necessary buffers for a single inference pass.

**Required Fields:**
- `tokenizer`: Handle for the sub-word tokenizer.
- `session`: Handle for the ONNX inference session.
- `inputIds`: A slice of 128 `int64` integers.
- `attentionMask`: A slice of 128 `int64` integers.
- `tokenTypeIds`: A slice of 128 `int64` integers.
- `outputData`: A slice of `128 * 384` (`49,152`) `float32` numbers to hold the raw model output.

## 4. The Implementation Pipeline

### Phase A: Initialization
1.  Initialize the ONNX Runtime environment.
2.  Load the Tokenizer from the specified JSON file.
3.  Bind the pre-allocated slices to ONNX Tensor handles. 
    - *Note*: Ensure the shapes match: `[1, 128]` for inputs and `[1, 128, 384]` for outputs.
4.  Create an Advanced Session using the tensors.

### Phase B: Processing (Individual Sentence)
For a given string `text`, perform the following:
1.  **Tokenization**: Convert the text into an array of integer IDs.
2.  **Formatting**: Ensure the sequence starts with ID `101` (`[CLS]`) and ends with ID `102` (`[SEP]`).
3.  **Padding**: Fill the `inputIds` buffer with the formatted IDs. If the sequence is shorter than 128, fill the remainder with `0`. Update `attentionMask` to `1` for valid tokens and `0` for padding.
4.  **Inference**: Execute the ONNX session. This will fill the `outputData` buffer.

### Phase C: Mean Pooling (Vector Condensing)
The model returns 128 vectors (one per token). You must condense them into one sentence-level vector:
1.  Initialize a new slice of 384 `float32`s (the `resultVector`).
2.  Loop through every token index `i` that was **not** padding.
3.  Add the values from the raw output at that index to the `resultVector`.
4.  After the loop, divide every element in `resultVector` by the `validTokenCount`.

## 5. Mathematical Functions

### Magnitude (L2 Norm)
Used for validation.
$$\text{magnitude} = \sqrt{\sum x_i^2}$$

### Cosine Similarity
Calculates the "angle" between vector $A$ and vector $B$.
$$\text{similarity} = \frac{A \cdot B}{\|A\| \|B\|}$$
*Where $A \cdot B$ is the dot product and $\|A\|$ is the magnitude.*

## 6. Success Criteria
| Sentence A | Sentence B | Expected Score |
| :--- | :--- | :--- |
| "I like cats" | "I love felines" | $> 0.80$ |
| "The sky is blue" | "The grass is green" | $0.40 - 0.60$ |
| "Coding is fun" | "I am eating lunch" | $< 0.30$ |
