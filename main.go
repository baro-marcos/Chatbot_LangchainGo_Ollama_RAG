package main

import (
	"bufio"
	"context"
	"fmt"
	"log"
	"math"
	"os"
	"strings"

	"github.com/tmc/langchaingo/documentloaders"
	"github.com/tmc/langchaingo/embeddings"
	"github.com/tmc/langchaingo/llms/ollama"
	"github.com/tmc/langchaingo/schema"
	"github.com/tmc/langchaingo/textsplitter"
)

// Hacemos un Vectorstore en memoria
// Estructura para representar un vector con metadatos
type Vector struct {
	ID          string
	Embedding   []float32
	Metadata    map[string]interface{}
	PageContent string
}

type InMemoryVectorStore struct {
	vectors map[string]Vector
}

// Función para crear un VectorStore en memoria.
func NewInMemoryVectorStore() *InMemoryVectorStore {
	return &InMemoryVectorStore{
		vectors: make(map[string]Vector),
	}
}

// Función para agregar un vector al VectorStore
func (s *InMemoryVectorStore) AddVector(vec Vector) {
	s.vectors[vec.ID] = vec
}

// Calculamos similitud del coseno entre dos vectores
func cosineSimilarity(a, b []float32) float32 {
	var dot, norma, normb float32
	for i := 0; i < len(a) && i < len(b); i++ {
		dot += a[i] * b[i]
		norma += a[i] * a[i]
		normb += b[i] * b[i]
	}
	if norma == 0 || normb == 0 {
		return 0
	}
	return dot / (float32(math.Sqrt(float64(norma))) * float32(math.Sqrt(float64(normb))))
}

/*func cosineSimilarity(a, b []float32) float32 {

	var dot, norma, normb float32
	minLen := len(a)
	if len(b) < minLen {
		minLen = len(b)
	}
	for i := 0; i < minLen; i++ {
		dot += a[i] * b[i]
		norma += a[i] * a[i]
		normb += b[i] * b[i]
	}
	if norma == 0 || normb == 0 {
		return 0
	}
	return dot / (float32(math.Sqrt(float64(norma))) * float32(math.Sqrt(float64(normb))))

} */

// Métodos para usar en la aplicación

// AddDocuments: recibe los docs de Langchaingo y el embedder, genera embeddings y los agrega al store
func (s *InMemoryVectorStore) AddDocuments(ctx context.Context, embedder embeddings.Embedder, docs []schema.Document) error {
	// Sacamos todos los textos primero
	var texts []string
	for _, doc := range docs {
		texts = append(texts, doc.PageContent)
	}

	// Generamos embeddings de todos los docs con EmbedDocuments
	embeddingsList, err := embedder.EmbedDocuments(ctx, texts)
	if err != nil {
		return fmt.Errorf("error embebiendo documentos: %w", err)
	}

	for i, em := range embeddingsList {
		id := fmt.Sprintf("doc-%d", i)
		vec := Vector{
			ID:          id,
			Embedding:   em,
			Metadata:    docs[i].Metadata,
			PageContent: docs[i].PageContent,
		}
		s.AddVector(vec)
	}

	return nil
}

// SimilaritySearch: toma una consulta de texto y retorna los docs más parecidos
func (s *InMemoryVectorStore) SimilaritySearch(ctx context.Context, embedder embeddings.Embedder, query string, k int) ([]schema.Document, error) {

	// Obtenemos y usamos EmbedQuery para la consulta
	qEm, err := embedder.EmbedQuery(ctx, query)
	if err != nil {
		return nil, fmt.Errorf("error embebiendo consulta: %w", err)
	}

	// Calculamos similitud con todos los vectores
	type scored struct {
		vec   Vector
		score float32
	}
	var scoreds []scored
	for _, vec := range s.vectors {
		score := cosineSimilarity(qEm, vec.Embedding)
		scoreds = append(scoreds, scored{vec: vec, score: score})
	}

	// Ordenamos (mayor a menor). Probar usar sort.Slice
	for i := 0; i < len(scoreds)-1; i++ {
		for j := i + 1; j < len(scoreds); j++ {
			if scoreds[j].score > scoreds[i].score {
				scoreds[i], scoreds[j] = scoreds[j], scoreds[i]
			}
		}
	}

	// Tomamos los top k
	var results []schema.Document
	for i := 0; i < k && i < len(scoreds); i++ {
		vec := scoreds[i].vec
		doc := schema.Document{
			PageContent: vec.PageContent,
			Metadata:    vec.Metadata,
		}
		results = append(results, doc)
	}
	return results, nil
}

// Estructura que representa los mensajes para la memoria del chat
type ChatTurn struct {
	Role    string // "Usuario" o "Asistente"
	Content string
}

// Chatbot con RAG

func main() {

	ctx := context.Background()

	// Historial del chat
	var chatHistory []ChatTurn

	// Inicializamos el LLM y Embeddings desde Ollama
	llm, err := ollama.New(ollama.WithModel("llama3.1:8b"))

	if err != nil {
		log.Fatalf("Error inicializando LLM: %v", err)
	}

	embedder, err := embeddings.NewEmbedder(llm)
	if err != nil {
		log.Fatalf("Error inicializando embeddings: %v", err)
	}

	// Cargamos y dividimos el archivo
	file, err := os.Open("Archivos/FAQ_Sonda_Lunar.txt")

	if err != nil {
		log.Fatal("Error al leer el archivo: ", err)
	}

	loader := documentloaders.NewText(file)

	//docs, err := textLoader.Load(ctx)
	//splitter := textsplitter.NewRecursiveCharacter()
	splitter := textsplitter.NewMarkdownTextSplitter(
		textsplitter.WithChunkSize(1536),
		textsplitter.WithChunkOverlap(128),
	)

	docs, err := loader.LoadAndSplit(ctx, splitter)

	if err != nil {
		log.Fatalf("Error cargando y dividiendo documentos: %v", err)
	}

	// Creamos el vector store y agregamos los documentos embebidos
	vectorStore := NewInMemoryVectorStore()
	err = vectorStore.AddDocuments(ctx, embedder, docs)
	if err != nil {
		log.Fatalf("Error agregando documentos al vector store: %v", err)
	}

	fmt.Println("RAG con memoria. Escribí tu pregunta o 'salir' para terminar")

	scanner := bufio.NewScanner(os.Stdin)

	for {

		fmt.Print("\n>>> ")

		if !scanner.Scan() {
			break
		}

		pregunta := strings.TrimSpace(scanner.Text())

		if strings.ToLower(pregunta) == "salir" {
			break
		}

		// Buscamos documentos relevantes
		relevantes, err := vectorStore.SimilaritySearch(ctx, embedder, pregunta, 3)
		if err != nil {
			log.Fatalf("Error en búsqueda semántica: %v", err)
		}

		// Creamos el contexto desde los documentos relevantes
		var contexto strings.Builder
		for _, doc := range relevantes {
			contexto.WriteString(doc.PageContent)
			contexto.WriteString("\n")
		}

		// Construimos el historial como contexto de conversación
		var historialPrompt strings.Builder
		for _, msg := range chatHistory {
			var prefix string
			if strings.ToLower(msg.Role) == "asistente" {
				prefix = "Asistente"
			} else {
				prefix = "Usuario"
			}
			historialPrompt.WriteString(fmt.Sprintf("%s: %s\n", prefix, msg.Content))
		}

		// Armamos prompt completo con memoria + contexto externo
		finalPrompt := fmt.Sprintf(`Estás en una conversación. Usa el contexto y el historial para responder de forma útil.

									Contexto relevante:
									%s

									Historial del chat:
									%s

									Usuario: %s
									Asistente:`,
			contexto.String(), historialPrompt.String(), pregunta)

		// Llamamos al modelo
		respuesta, err := llm.Call(ctx, finalPrompt)
		if err != nil {
			log.Fatalf("Error generando respuesta: %v", err)
		}

		// Guardamos en el historial
		chatHistory = append(chatHistory, ChatTurn{
			Role:    "usuario",
			Content: pregunta,
		}, ChatTurn{
			Role:    "asistente",
			Content: respuesta,
		})

		// Mostramos la respuesta
		fmt.Println("\n Respuesta:")
		fmt.Println(respuesta)
	}

}
