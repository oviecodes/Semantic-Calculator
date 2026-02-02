# Embedding Filter: The Technical Deep Dive

This document provides a sequential, step-by-step breakdown of how the `EmbeddingFilter` (the semantic router) works. It is designed to be read in order, from the "Why" to the "How."

---

## 1. High-Level Concept: What is this?

The **Embedding Filter** is the "brain" of the semantic router. Instead of using keywords or regex to decide where to send a prompt, it treats the prompt as a mathematical point in a 384-dimensional "map of meaning."

*   **The Goal**: Understand if a prompt is about "coding," "fast-chat," or something else.
*   **The Method**: Compare the "point" representing the user's prompt against the "center point" of each category.
*   **The Tool**: A local Transformer model (`MiniLM-L6-v2`) running via **ONNX Runtime**.
*   **Code Reference**: The core data structure is defined in the `EmbeddingFilter` struct [Lines 28-41](file:///Users/a/Documents/side_projects/llm-router/cmd/internal/router/filters/embedding.go#L28-L41).

---

## 2. Setting the Stage: Initialization

Before the router can handle a single request, it must prepare its environment.

### A. Finding the C++ Runtime (CGO)
ONNX Runtime is written in C++. Go talks to it using CGO.
*   **Discovery Logic**: The code searches for `libonnxruntime` using the `resolveLibPath` function [Lines 77-116](file:///Users/a/Documents/side_projects/llm-router/cmd/internal/router/filters/embedding.go#L77-L116). It checks environment variables, config files, and standard system paths (like Homebrew on macOS). 
*   **Library Loading**: The actual environment initialization happens in `NewEmbeddingFilter` [Lines 46-57](file:///Users/a/Documents/side_projects/llm-router/cmd/internal/router/filters/embedding.go#L46-L57).

### B. Binding Tensors to Buffers (The "Zero-Alloc" Strategy)
This is a critical performance optimization found in `loadModel` [Lines 166-183](file:///Users/a/Documents/side_projects/llm-router/cmd/internal/router/filters/embedding.go#L166-L183). 
In machine learning, a **Tensor** is a multi-dimensional array. Instead of creating new arrays for every request, we create them **once** in the `EmbeddingFilter` struct (Lines 62-65) and "link" them to the ONNX runtime.

*   **Input Tensors (`shape` = [1, 128]) [Lines 166-169]**:
    *   **Batch Size (`1`)**: We process exactly one prompt at a time for lowest latency.
    *   **Sequence Length (`128`)**: The fixed-size "window" the model processes.
    *   **`input_ids`**: The numerical fingerprints of words (e.g., "hello" $\rightarrow$ `7592`).
    *   **`attention_mask`**: A list of `1`s (words) and `0`s (padding). This tells the model to ignore the empty space at the end of the 128-slot window.
    *   **`token_type_ids`**: Zeros, since we only process a single sentence at a time.
*   **Output Tensor (`shape` = [1, 128, 384]) [Lines 170-171]**:
    *   **`outputData`**: The model produces a vector (384 numbers) for every single one of the 128 slots.

**Workflow**: 
1. Your Go code writes word IDs into the `f.inputIds` slice.
2. The C++ runtime reads directly from that memory.
3. The runtime writes the answers directly back into your `f.outputData` slice.
4. **Efficiency**: Zero new memory is allocated per request.

### C. Calculating "Centroids" (Mega-Meanings)
This happens once at startup in the `initializeIntentClusters` function [Lines 191-243](file:///Users/a/Documents/side_projects/llm-router/cmd/internal/router/filters/embedding.go#L191-L243).
1.  **Merging [Lines 193-211]**: It combines your custom examples with built-in system defaults (like those in `defaults.go`).
2.  **Vector Summation [Lines 220-232]**: It turns every example phrase into a 384-dimension vector by calling `calculateEmbedding`.
3.  **Averaging [Lines 233-241]**: It adds them all up and divides by the count.
4.  **Result**: You get a **Centroid**—a single vector that represents the exact "middle" or "vibe" of a category like "coding." 

*   *Performance Note*: Later, we only compare a user prompt to **one vector per group** (e.g., 5 total) instead of comparing it to every example phrase (e.g., 500 total).

---

## 3. The Live Loop: Handling a Request

When a user sends a message, it goes through the `Filter` method [Lines 332-384](file:///Users/a/Documents/side_projects/llm-router/cmd/internal/router/filters/embedding.go#L332-L384).

### Step 1: Tokenization [Lines 251-274]
Inside `calculateEmbedding`, the text is broken into sub-words. 
*   **Special Tokens [Lines 260-274]**: BERT-style models require `[CLS]` (ID 101) at the start and `[SEP]` (ID 102) at the end. The code manually ensures these are present if the tokenizer doesn't add them.

### Step 2: Local Inference (`calculateEmbedding`) [Lines 245-329]
This is the heart of the engine. It turns raw text into a 384-dimensional vector.

#### 1. Concurrency Control [Lines 247-248]
```go
f.mu.Lock()
defer f.mu.Unlock()
```
*   **Why**: Since we reuse the *same* physical memory buffers (`f.inputIds`, etc.) for every request to save speed, we must ensure only one request uses them at a time. Without this, two overlapping requests would corrupt each other's input data.

#### 2. Tokenization [Lines 251-274]
*   **Encoding [Line 251]**: Uses the `tokenizer.json` to break "hello world" into sub-word IDs.
*   **BERT Requirements [Lines 261-274]**: MiniLM is a BERT-family model. It *requires* the sequence to start with ID `101` (`[CLS]`) and end with `102` (`[SEP]`). If the tokenizer doesn't add these automatically, this block manually injects them and rebuilds the attention mask (setting it to `1` for the new tokens).

#### 3. Buffer Alignment (Padding) [Lines 277-287]
*   **The Loop**: It copies the word IDs into the `f.inputIds` slice that the ONNX runtime is "watching."
*   **Padding [Line 283]**: If your sentence is only 10 tokens long, it fills the remaining 118 slots with `0` (the `[PAD]` token ID). This ensures the model always receives a consistent 128-length input.

#### 4. The Neural Network "Run" [Line 290]
*   `f.session.Run()`: This is the CGO call. It hands control to the C++ ONNX Runtime, which performs the billions of matrix multiplications required by the Transformer. The results are written directly into the `f.outputData` slice.

#### 5. Mean Pooling (Vector Condensing) [Lines 297-313]
The model doesn't give back one vector; it gives back 128 vectors (one for every word slot). We need a single vector representing the *entire* sentence.
*   **The Summation [Lines 300-307]**: It loops through the `outputData` and sums up the vectors for every *valid* token (ignoring the padding).
*   **The Average [Lines 310-313]**: It divides the sum by the number of valid tokens. 
*   **Analogy**: If you have the "location" of every word in a sentence, the average is the "center of gravity" for the whole thought.

#### 6. Validation & Debug [Lines 316-327]
*   **Magnitude**: Calculates the length of the final vector using the Pythagorean theorem ($a^2 + b^2...$). If the magnitude is 0, the model failed.
*   **Logging**: Prints the text, token count, and magnitude to the debug log.

---

### How it ties together
1.  **Startup**: `initializeIntentClusters` calls this function repeatedly to create the "search targets" (Centroids).
2.  **Runtime**: `Filter` calls this function **once** to turn the user's prompt into a vector for comparison.

---

### Step 3: Semantic Matching (Cosine Similarity) [Lines 346-360]
The `Filter` method compares the prompt vector to each category's Centroid using `cosineSimilarity` [Lines 441-452](file:///Users/a/Documents/side_projects/llm-router/cmd/internal/router/filters/embedding.go#L441-L452).
*   **The Match Loop [Lines 349-359]**: It calculates the similarity score for every group and tracks which one is the "winner."
*   **Thresholding [Lines 362-379]**: If the best match score is too low (e.g., `< 0.5`), the router refuses to guess and falls back to your `DefaultGroup`. This prevents routing "What's the weather?" to a "coding" bucket just because it was the "closest" among unrelated options.

### Step 4: Resolving Candidates [Lines 386-437]
Once a group is chosen, `resolveCandidates` translates that decision into a list of allowed LLM providers.
*   **Capability Discovery [Lines 411-413]**: If no specific providers are listed for a group, it automatically finds providers with the required capability (e.g., "coding").
*   **Filtering [Lines 419-436]**: It intersects the decision's "allow list" with the original list of candidates to produce the final routed pool.

---

## 4. Why This Architecture? (Trade-offs)

| Decision | Benefit | Trade-off |
| :--- | :--- | :--- |
| **Local ONNX** | Incredible speed (<10ms) & $0 cost. | Requires C++ libraries and `.onnx` files. |
| **Single Centroids** | Low CPU usage; search speed never slows down. | Slight loss of nuance compared to full search. |
| **Pre-allocated Memory** | Zero garbage collection; high throughput. | Requires a Mutex (one request at a time). |

---

## 5. Summary of Design Rationale

1.  **Privacy**: Prompts are analyzed locally for routing before being sent to an LLM.
2.  **Latency**: Routing adds almost zero delay to the user experience.
3.  **Simplicity**: You can add a new "vibe" to the router just by adding 3 examples to a config file; no training or complex math required from the user.
