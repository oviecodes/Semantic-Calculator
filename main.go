/**
	Simple CLI that takes in a prompt or argument,
	Then calculates it's semantic similiarity to the cetroid of already defined "tags"
**/

package main

import (
	"bufio"
	"fmt"
	"os"
	"semantic_calculator/semantics"
)

func main() {

	fmt.Println("This is a similarity calculator build using local onnx embeddings")
	SemanticCalculator, err := semantics.NewSemanticCalculator()

	if err != nil {
		fmt.Println("Error: Problem loading local semantic calculator")
		return
	}

	var sentences []string
	scanner := bufio.NewScanner(os.Stdin)

	for i := range 2 {
		fmt.Printf("Enter sentence number %d: ", i+1)

		if !scanner.Scan() {
			return
		}

		message := scanner.Text()
		sentences = append(sentences, message)
		fmt.Println("")
	}

	fmt.Println("Calculating semantic similarity")
	var embeddings [][]float32

	for i := range sentences {
		embedding, err := SemanticCalculator.CalculateEmbeddings(sentences[i])

		if err != nil {
			fmt.Printf("Error: Unable to calculate embedding of sentence %d \n", i+1)
			fmt.Printf("Error: %v", err)
			return
		}

		embeddings = append(embeddings, embedding)
	}

	similarity := SemanticCalculator.CosineSimilarity(embeddings[0], embeddings[1])

	fmt.Printf("The similarity between both sentences is %v", similarity)
}
