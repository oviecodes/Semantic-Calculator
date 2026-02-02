# Challenge: Build a Semantic Similarity Calculator from Scratch

Your goal is to build a standalone Go program that can take two strings and calculate how semantically similar they are using local AI models.

## The Mission
Create a new Go project that:
1.  Loads a local ONNX model and Tokenizer.
2.  Converts two arbitrary sentences into 384-dimensional vectors.
3.  Performs **Mean Pooling** to condense word vectors into a sentence vector.
4.  Calculates the **Cosine Similarity** between those two vectors.
5.  Prints a similarity score (0.0 to 1.0).

---

## Technical Requirements
- **Language**: Go
- **Key Libraries**: 
    - `github.com/yalue/onnxruntime_go` (Inference)
    - `github.com/sugarme/tokenizer` (Pre-processing)
- **Model Parameters**:
    - `MaxSeqLength`: 128
    - `EmbeddingDim`: 384
- **Optimizations**: Try to achieve "Zero-Allocation" inference by pre-allocating your input/output buffers in a struct.

---

## Necessary Assets
You will need to copy these from the main project into an `assets/` folder in your new lab:
1.  `assets/models/embedding.onnx`
2.  `assets/models/tokenizer.json`

---

## Success Criteria (The Test)
Try to get the following approximate scores:
- **"I love coding in Go"** vs **"Programming in Golang is fun"** $\rightarrow$ Score $> 0.85$
- **"The weather is nice"** vs **"I am eating an apple"** $\rightarrow$ Score $< 0.30$

---

## Practical Tips
- Remember that BERT models (MiniLM) expect sentences to be wrapped in `[CLS]` and `[SEP]` tokens.
- Don't forget that `onnxruntime` requires a shared library (`.dylib`/`.so`) to be present on your system (`brew install onnxruntime`).

**Good luck! Let me know when you've initialized the project or if you hit a road-block with the buffer alignment.**
