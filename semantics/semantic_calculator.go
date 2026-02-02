package semantics

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sync"

	"github.com/sugarme/tokenizer"
	"github.com/sugarme/tokenizer/pretrained"
	ort "github.com/yalue/onnxruntime_go"
	"go.uber.org/zap"
)

const (
	ModelPath    = "assets/models/embedding.onnx"
	TokenPath    = "assets/models/tokenizer.json"
	MaxSeqLength = 128
	EmbeddingDim = 384
)

type SemanticCalculator struct {
	tokenizer *tokenizer.Tokenizer
	session   *ort.AdvancedSession
	mu        sync.Mutex
	logger    *zap.Logger

	inputIds      []int64
	attentionMask []int64
	tokenTypeIds  []int64
	outputData    []float32
}

func NewSemanticCalculator() (*SemanticCalculator, error) {
	if !ort.IsInitialized() {
		ort.SetSharedLibraryPath("/opt/homebrew/lib/libonnxruntime.dylib")
		err := ort.InitializeEnvironment()

		if err != nil {
			return nil, err
		}
	}

	sc := &SemanticCalculator{
		inputIds:      make([]int64, MaxSeqLength),
		attentionMask: make([]int64, MaxSeqLength),
		tokenTypeIds:  make([]int64, MaxSeqLength),
		outputData:    make([]float32, MaxSeqLength*EmbeddingDim),
		logger:        &zap.Logger{},
	}

	err := sc.loadModel()

	if err != nil {
		fmt.Println("Failed to load the embedding model")
		return nil, err
	}

	return sc, nil
}

func (sc *SemanticCalculator) loadModel() error {

	tokenizerPath := resolveFinalPath(TokenPath)
	fmt.Printf("Tokenizer path %v \n", tokenizerPath)

	if _, err := os.Stat(tokenizerPath); err == nil {
		tk, err := pretrained.FromFile(tokenizerPath)
		if err != nil {
			fmt.Printf("Error loading tokenizer: %v\n", err)
		}
		fmt.Printf("tokenizer value %v  \n", tk)
		if tk != nil {
			sc.tokenizer = tk
			fmt.Println("using original tokenizer")
		} else {
			fmt.Println("cannot use main tokenizer, falling back to inbuilt bert tokenizer")
			sc.tokenizer = pretrained.BertBaseUncased()
		}
	}

	modelPath := resolveFinalPath(ModelPath)
	fmt.Printf("Model path %v \n", modelPath)

	if _, err := os.Stat(modelPath); err != nil {
		return err
	}

	inputShape := ort.NewShape(1, MaxSeqLength)
	inputIdsTensor, _ := ort.NewTensor(inputShape, sc.inputIds)
	maskTensor, _ := ort.NewTensor(inputShape, sc.attentionMask)
	typeIdsTensor, _ := ort.NewTensor(inputShape, sc.tokenTypeIds)

	outputShape := ort.NewShape(1, MaxSeqLength, EmbeddingDim)
	outputDataTensor, _ := ort.NewTensor(outputShape, sc.outputData)

	session, err := ort.NewAdvancedSession(
		modelPath,
		[]string{"input_ids", "attention_mask", "token_type_ids"},
		[]string{"token_embeddings"},
		[]ort.Value{inputIdsTensor, maskTensor, typeIdsTensor},
		[]ort.Value{outputDataTensor},
		nil,
	)

	if err != nil {
		return err
	}

	sc.session = session

	return nil
}

func (sc *SemanticCalculator) CalculateEmbeddings(text string) ([]float32, error) {
	sc.mu.Lock()
	defer sc.mu.Unlock()

	en, err := sc.tokenizer.EncodeSingle(text, true)

	if err != nil {
		return nil, err
	}

	ids := en.GetIds()
	mask := en.GetAttentionMask()
	typeIds := en.GetTypeIds()

	if len(ids) > 0 && ids[0] != 101 {
		newIds := []int{101}
		newIds = append(newIds, ids...)

		if newIds[len(newIds)-1] != 102 {
			newIds = append(newIds, 102)
		}
		ids = newIds
		// Resync mask
		mask = make([]int, len(ids))
		for i := range mask {
			mask[i] = 1
		}
		typeIds = make([]int, len(ids))
	}

	for i := range MaxSeqLength {
		if i < len(ids) {
			sc.inputIds[i] = int64(ids[i])
			sc.attentionMask[i] = int64(mask[i])
			sc.tokenTypeIds[i] = int64(typeIds[i])
		} else {
			sc.inputIds[i] = 0
			sc.attentionMask[i] = 0
			sc.tokenTypeIds[i] = 0
		}
	}

	err = sc.session.Run()
	if err != nil {
		return nil, err
	}

	embedding := make([]float32, EmbeddingDim)
	var validTokens float32

	for i := range MaxSeqLength {
		if i < len(ids) {
			validTokens++
			for d := range EmbeddingDim {
				embedding[d] += sc.outputData[i*EmbeddingDim+d]
			}
		}
	}

	if validTokens > 0 {
		for d := range EmbeddingDim {
			embedding[d] /= validTokens
		}
	}

	return embedding, nil

}

func (sc *SemanticCalculator) CosineSimilarity(a, b []float32) float64 {
	var dot, normA, normB float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		normA += float64(a[i]) * float64(a[i])
		normB += float64(b[i]) * float64(b[i])
	}
	if normA == 0 || normB == 0 {
		return 0
	}
	return dot / (math.Sqrt(normA) * math.Sqrt(normB))
}

func resolveFinalPath(path string) string {
	finalPath := path
	if _, err := os.Stat(TokenPath); os.IsNotExist(err) && !filepath.IsAbs(path) {
		tryPaths := []string{
			filepath.Join("..", "..", path),
			filepath.Join("..", path),
		}
		for _, tp := range tryPaths {
			if _, err := os.Stat(tp); err == nil {
				finalPath = tp
				break
			}
		}
	}

	return finalPath
}
