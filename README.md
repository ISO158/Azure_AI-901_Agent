# Simulador da prova AI-901

Simulador de questões para a certificação Microsoft Azure AI Fundamentals (AI-901). As questões são geradas por um modelo de linguagem a partir de trechos da documentação oficial da Microsoft, recuperados por busca vetorial (RAG).

Projeto de estudo, sem vínculo com a Microsoft.

## Como funciona

1. **Documentos:** `scraper_docs.py` baixa páginas do Microsoft Learn e salva o texto em `docs/`.
2. **Vetores:** `vectorizator.py` divide o texto em blocos de até cerca de 800 caracteres, gera os embeddings com `paraphrase-multilingual-MiniLM-L12-v2` e grava o índice FAISS em `vectors/`.
3. **Questões:** `simulator.py` busca os trechos mais próximos dos tópicos sorteados e pede ao modelo 5 questões por vez, em português ou inglês.
4. **Histórico:** cada resposta vai para `history.csv`. Perguntas já respondidas não se repetem, e os tópicos com mais erros voltam nas próximas rodadas.

O modelo usado é o **DeepSeek** (`deepseek-v4-flash`), chamado por API. Sem o índice FAISS, o simulador lê as páginas do Microsoft Learn na hora.

## Como rodar

Testado com Python 3.11 no Windows. É preciso ter uma chave da API do DeepSeek.

```bash
git clone https://github.com/ISO158/Azure_AI-901_Agent.git
cd Azure_AI-901_Agent
pip install -r requirements.txt
```

Crie um arquivo `.env` na raiz:

```
MINHA_CHAVE_DEEPSEEK=sua-chave
```

Depois:

```bash
python simulator.py
```

Abra http://127.0.0.1:5000 no navegador. O índice já está no repositório. Para refazê-lo, rode `python scraper_docs.py` e `python vectorizator.py`.

## Tecnologias

Python, Flask, FAISS, Sentence Transformers, Beautiful Soup e API do DeepSeek.

## Limitações

- As questões são geradas por IA e podem ter erros. Confira na documentação oficial.
- Não são questões reais da prova.
- Os documentos foram baixados em uma data fixa e podem ficar desatualizados.
- Não há avaliação automática da qualidade das questões.
- Roda localmente, para um usuário por vez.
