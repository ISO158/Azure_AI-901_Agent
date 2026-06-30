import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Modelo multilíngue: suporta 50+ idiomas (PT-BR, EN, ES, etc.)
# Dimensão de embedding: 384 — compatível com FAISS IndexFlatL2
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
DOCS_DIR = "docs"
VECTORS_DIR = "vectors"
INDEX_PATH = os.path.join(VECTORS_DIR, "rag.index")
CHUNKS_PATH = os.path.join(VECTORS_DIR, "chunks.txt")
CHUNKS_META_PATH = os.path.join(VECTORS_DIR, "chunks_meta.txt")

# Parâmetros de chunking semântico
MAX_CHUNK_CHARS = 800    # tamanho máximo de cada chunk em caracteres
MIN_CHUNK_CHARS = 150    # parágrafos menores que isso são mesclados ao próximo

def chunk_por_paragrafos(conteudo, nome_arquivo):
    """
    Divide o texto em chunks semânticos baseados em parágrafos.
    - Respeita quebras naturais de parágrafo (\n\n)
    - Agrupa parágrafos curtos até atingir um tamanho razoável
    - Nunca corta no meio de uma palavra ou frase
    - Cada chunk recebe metadado com o arquivo de origem
    """
    # Divide por parágrafos (quebra dupla de linha)
    paragrafos = [p.strip() for p in conteudo.split("\n\n") if p.strip()]
    
    chunks = []
    metadados = []
    buffer = ""
    
    for i, par in enumerate(paragrafos):
        # Se adicionar este parágrafo ao buffer ainda cabe no limite, acumula
        if len(buffer) + len(par) + 2 <= MAX_CHUNK_CHARS:
            buffer = (buffer + "\n\n" + par).strip() if buffer else par
        else:
            # Buffer atual está pronto → salva como chunk
            if len(buffer) >= MIN_CHUNK_CHARS:
                chunks.append(buffer)
                metadados.append(nome_arquivo)
            else:
                # Buffer muito curto: mescla com o parágrafo atual mesmo
                # que exceda um pouco o MAX_CHUNK_CHARS
                buffer = (buffer + "\n\n" + par).strip()
                continue
            
            # Começa novo buffer com o parágrafo atual
            buffer = par
    
    # Não esquecer o último buffer
    if buffer and len(buffer) >= MIN_CHUNK_CHARS:
        chunks.append(buffer)
        metadados.append(nome_arquivo)
    
    return chunks, metadados


def build_rag():
    if not os.path.exists(VECTORS_DIR):
        os.makedirs(VECTORS_DIR)
    
    arquivos = sorted([f for f in os.listdir(DOCS_DIR) if f.endswith(".txt")])
    
    if not arquivos:
        print("Nenhum arquivo .txt encontrado na pasta docs/. Execute scraper_docs.py primeiro.")
        return
    
    todos_chunks = []
    todos_metadados = []
    
    for f in arquivos:
        caminho = os.path.join(DOCS_DIR, f)
        with open(caminho, "r", encoding="utf-8") as file:
            conteudo = file.read()
        
        chunks, metadados = chunk_por_paragrafos(conteudo, f)
        todos_chunks.extend(chunks)
        todos_metadados.extend(metadados)
        print(f"  {f}: {len(chunks)} chunks gerados ({len(conteudo)} caracteres)")
    
    print(f"\nTotal: {len(todos_chunks)} chunks de {len(arquivos)} arquivos.")
    print(f"Vetorizando com {model.get_embedding_dimension()} dimensões...")
    
    embeddings = model.encode(todos_chunks, show_progress_bar=True)
    
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings).astype('float32'))
    
    faiss.write_index(index, INDEX_PATH)
    
    # Salva chunks e metadados
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        f.write("|||".join(todos_chunks))
    with open(CHUNKS_META_PATH, "w", encoding="utf-8") as f:
        f.write("|||".join(todos_metadados))
    
    print(f"Sucesso! Índice RAG salvo em: {INDEX_PATH}")
    print(f"  Chunks: {CHUNKS_PATH}")
    print(f"  Metadados: {CHUNKS_META_PATH}")

if __name__ == "__main__":
    build_rag()