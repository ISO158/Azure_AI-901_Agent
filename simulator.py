#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
simulator.py
============

Simulador de provas Microsoft Azure AI Fundamentals (AI-901) com Flask.

Usa a API do DeepSeek V4 Flash (modelo `deepseek-v4-flash`) para gerar
questoes de multipla escolha no estilo da prova. O usuario responde clicando:
  - acertou  -> a alternativa fica verde
  - errou    -> a alternativa fica vermelha, mostra qual era a correta (verde)
                e exibe a explicacao logo abaixo.

Cada resposta e gravada em `history.csv` (pergunta, alternativas, correta,
resposta do usuario, acertou/errou, etc.) e essas perguntas NUNCA se repetem.

Gera apenas 5 perguntas por vez para nao sobrecarregar o modelo.

Fonte de dados (em ordem de prioridade):
  1. Web scraping da pagina oficial da certificacao no Microsoft Learn
     (configurado via CERT_URL). Extrai e injeta o conteudo da pagina como
     contexto para o modelo gerar questoes fieis ao exame.
  2. RAG opcional: se existir uma base vetorizada em `vectors/index.pkl`
     (gerada pelo `vectorizator.py` a partir de arquivos .txt na pasta
     `docs/`), ela e usada como fallback.
  3. Se nenhuma das anteriores estiver disponivel, o modelo gera questoes
     usando apenas seu conhecimento interno.

Como rodar:
    set DEEPSEEK_API_KEY=sk-sua-chave        (Windows CMD)
    $env:DEEPSEEK_API_KEY="sk-sua-chave"     (PowerShell)
    pip install flask requests beautifulsoup4
    python simulator.py
    Abra http://127.0.0.1:5000 no navegador.
"""

# --- 1. Importações da Biblioteca Padrão (Python) ---
import os
import csv
import json
import random
import time
import threading
from datetime import datetime
from collections import defaultdict

# --- 2. Importações de Terceiros (Flask, Requests, etc.) ---
import requests
from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv

# --- 3. Bibliotecas de IA (Sentence Transformers/FAISS) ---
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Modelo multilíngue (PT-BR, EN, ES) carregado uma vez ao iniciar o servidor
# Dimensão: 384 — mesmo tamanho do all-MiniLM-L6-v2, mas com suporte multilíngue
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

# --- 4. Inicialização de Variáveis Globais ---
# ... restante do seu código ...

# --------------------------------------------------------------------------- #
# Configuracao
# --------------------------------------------------------------------------- #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAG_INDEX_PATH = os.path.join(BASE_DIR, "vectors", "rag.index")
CHUNKS_PATH = os.path.join(BASE_DIR, "vectors", "chunks.txt")
HISTORY_CSV = os.path.join(BASE_DIR, "history.csv")

# =========================================================================== #
#  >>> COLE A SUA CHAVE DO DEEPSEEK AQUI <<<
#  Coloque a chave entre as aspas, ex.: MINHA_CHAVE_DEEPSEEK = "sk-1234abcd..."
#  Se deixar vazio (""), o script usa a variavel de ambiente DEEPSEEK_API_KEY.
#  ATENCAO: nao compartilhe/comite este arquivo com a chave preenchida.

import os
from dotenv import load_dotenv

# Carrega as variáveis do arquivo .env
load_dotenv()

# 1. Tenta recuperar do arquivo .env usando o nome que você definiu lá
chave_do_env = os.getenv("MINHA_CHAVE_DEEPSEEK")

# 2. Define a prioridade: 
#    Primeiro olha o .env, se não tiver, olha a variável de ambiente do sistema DEEPSEEK_API_KEY
DEEPSEEK_API_KEY = (chave_do_env or os.environ.get("DEEPSEEK_API_KEY", "")).strip()

# Validando se a chave foi encontrada de alguma das formas
if not DEEPSEEK_API_KEY:
    raise ValueError(
        "Chave API do DeepSeek não encontrada! "
        "Certifique-se de definir MINHA_CHAVE_DEEPSEEK no arquivo .env ou a variável DEEPSEEK_API_KEY no sistema."
    )

print(f"Chave carregada com sucesso! (Início da chave: {DEEPSEEK_API_KEY[:5]}...)")

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = "deepseek-v4-flash"

# Exame atual (ai-901 substituiu ai-900 em 2025)
# Exame atual (ai-901 substituiu ai-900 em 2025)
EXAME = "ai-901"

# Adicionamos o Study Guide (Guia de Estudo) que contém os pesos e tópicos reais
URLS_MICROSOFT = {
    "Português do Brasil": [
        "https://learn.microsoft.com/pt-br/credentials/certifications/exams/ai-901",
        "https://learn.microsoft.com/pt-br/credentials/certifications/resources/study-guides/ai-901",
        "https://learn.microsoft.com/pt-br/training/paths/ai-concepts/",
        "https://learn.microsoft.com/pt-br/training/paths/get-started-ai-apps-agents/",
        "https://learn.microsoft.com/pt-br/training/paths/implement-content-understanding/",
        "https://learn.microsoft.com/pt-br/dynamics365/finance/finance-insights/confusion-matrix",
        "https://learn.microsoft.com/pt-br/azure/cognitive-services/anomaly-detector/",
        "https://learn.microsoft.com/pt-br/azure/cognitive-services/luis/",
        "https://learn.microsoft.com/pt-br/azure/machine-learning/",
        "https://learn.microsoft.com/pt-br/azure/cognitive-services/computer-vision/",
        "https://learn.microsoft.com/pt-br/azure/architecture/data-guide/technology-choices/natural-language-processing",
        "https://learn.microsoft.com/pt-br/azure/bot-service/",
        "https://learn.microsoft.com/pt-br/azure/cognitive-services/speech-service/index-speech-to-text",
        "https://learn.microsoft.com/pt-br/azure/cognitive-services/speech-service/index-speech-translation"
    ],
    "English": [
        "https://learn.microsoft.com/en-us/credentials/certifications/exams/ai-901",
        "https://learn.microsoft.com/en-us/credentials/certifications/resources/study-guides/ai-901",
        "https://learn.microsoft.com/en-us/training/paths/ai-concepts/",
        "https://learn.microsoft.com/en-us/training/paths/get-started-ai-apps-agents/",
        "https://learn.microsoft.com/en-us/training/paths/implement-content-understanding/"
    ]
}

QUESTIONS_PER_BATCH = 5

CSV_FIELDS = [
    "timestamp", "topico", "pergunta",
    "opcao_a", "opcao_b", "opcao_c", "opcao_d",
    "correta", "resposta_usuario", "acertou", "explicacao",
]

# Lock para escrita concorrente no CSV / set de perguntas
_lock = threading.Lock()

# Conjunto em memoria com as perguntas ja vistas (normalizadas), para garantir
# que o agente nunca repita. E populado a partir do CSV no startup e recebe as
# novas perguntas assim que sao geradas.
_perguntas_vistas = set()

# Cache separado por idioma para não misturar o contexto
_web_cache = {
    "Português do Brasil": {"conteudo": "", "timestamp": 0},
    "English": {"conteudo": "", "timestamp": 0}
}

app = Flask(__name__)

# --------------------------------------------------------------------------- #
# Topicos oficiais do AI-901 (benchmark do exame atual)
# Distribuicao aproximada de skills medidas pela Microsoft:
#   - Workloads e consideracoes de IA (incl. IA Responsavel)         15-20%
#   - Principios de machine learning no Azure                        20-25%
#   - Computer Vision no Azure                                       15-20%
#   - Natural Language Processing (NLP) no Azure                     15-20%
#   - IA Generativa no Azure                                         15-20%
# --------------------------------------------------------------------------- #

# Tópicos mapeados por idioma para evitar que o modelo "escorregue" de volta para o PT-BR
TOPICOS_AI901 = {
    "Português do Brasil": [
        "IA Responsável: Diretrizes e considerações práticas para os 6 pilares (Imparcialidade, Confiabilidade/Segurança, Privacidade/Segurança, Inclusão, Transparência e Responsabilidade)",
        "Funcionamento de Modelos Generativos: Mecanismos base, tokens, fundamentação (grounding), alucinações e o papel da engenharia de prompt",
        "Seleção de Modelos: Como identificar o modelo de IA apropriado com base nas funcionalidades exigidas pelo cenário de negócio",
        "Implantação e Configuração: Opções de implantação de modelos e parâmetros de configuração (temperatura, top_p, max tokens, etc.)",
        "Cargas de Trabalho Comuns de IA: Cenários de uso para IA Generativa, agentes autônomos, análise de texto, fala, pesquisa visual computacional e extração de informações",
        "Técnicas de Análise de Texto: Extração de palavras-chave, detecção de entidades (NER), análise de sentimento e técnicas de resumo (summarization)",
        "Recursos de Fala: Funcionalidades, capacidades e limitações do reconhecimento de fala (Speech-to-Text) e síntese de fala (Text-to-Speech)",
        "Visão Computacional e Imagem: Recursos de análise visual tradicional e o uso de modelos generativos de imagem (ex: DALL-E)",
        "Extração Multimodal de Informações: Técnicas para extrair dados estruturados a partir de texto, imagens, áudio e vídeos combinados",
        
        # --- BLOCO 2: Implementação Prática usando Microsoft Foundry (55 a 60%) ---
        "Engenharia de Prompt no Foundry: Criação e estruturação eficaz de prompts de sistema (System Prompts) e prompts de usuário (User Prompts)",
        "Interação no Portal Foundry: Como implantar um modelo e interagir diretamente com ele através do playground/portal",
        "Desenvolvimento de Chat com SDK: Criação de aplicativos clientes de chat leves utilizando o SDK do Microsoft Foundry (sintaxe Python)",
        "Soluções de Agentes no Foundry: Como criar, configurar e testar uma solução de agente único (Single-Agent) dentro do portal do Foundry",
        "Desenvolvimento de Clientes para Agentes: Construção de uma aplicação cliente leve em Python para interagir com o agente criado",
        "Aplicações de Texto e Fala no Foundry: Desenvolvimento de apps leves de análise de texto e integração com ferramentas do Azure Speech",
        "Prompts Multimodais de Voz: Como responder a comandos e prompts falados utilizando modelos multimodais já implantados no Foundry",
        "Aplicações de Visão e Imagem no Foundry: Interpretação de dados visuais em prompts usando modelos multimodais e geração de novas saídas visuais",
        "Extração de Informações com Azure Content Understanding: Uso da ferramenta dentro do Foundry para extrair dados complexos de documentos, formulários, imagens, áudios e vídeos",
        "Desenvolvimento de Apps com Content Understanding: Criação de aplicações leves em Python integradas aos recursos de extração de conteúdo",
        
        # --- REQUISITOS DE BASE ---
        "Pré-requisitos Técnicos: Sintaxe essencial de programação Python, técnicas de desenvolvimento de software e familiaridade com o ecossistema e recursos do Azure"
    ],
    "English": [
        "Responsible AI: Guidelines and practical considerations for the 6 pillars (Fairness, Reliability and Safety, Privacy and Security, Inclusiveness, Transparency, and Accountability)",
        "Generative Models Functioning: Core mechanisms, tokens, grounding, hallucinations, and the role of prompt engineering",
        "Model Selection: How to identify the appropriate AI model based on the capabilities required by the business scenario",
        "Deployment and Configuration: Model deployment options and configuration parameters (temperature, top_p, max tokens, etc.)",
        "Common AI Workloads: Use cases for Generative AI, autonomous agents, text analysis, speech, computer vision, and information extraction",
        "Text Analysis Techniques: Keyphrase extraction, named entity recognition (NER), sentiment analysis, and summarization techniques",
        "Speech Features: Functionalities, capabilities, and limitations of Speech-to-Text and Text-to-Speech",
        "Computer Vision and Image: Traditional visual analysis features and the use of generative image models (e.g., DALL-E)",
        "Multimodal Information Extraction: Techniques to extract structured data from combined text, images, audio, and video",
        
        # --- BLOCK 2: Practical Implementation using Microsoft Foundry (55 to 60%) ---
        "Prompt Engineering in Foundry: Effective creation and structuring of system prompts and user prompts",
        "Foundry Portal Interaction: How to deploy a model and interact directly with it through the playground/portal",
        "Chat Development with SDK: Building lightweight chat client applications using the Microsoft Foundry SDK (Python syntax)",
        "Agent Solutions in Foundry: How to create, configure, and test a single-agent solution within the Foundry portal",
        "Client Development for Agents: Building a lightweight client application in Python to interact with the created agent",
        "Text and Speech Applications in Foundry: Developing lightweight text analysis apps and integrating with Azure Speech tools",
        "Multimodal Voice Prompts: How to respond to spoken commands and prompts using multimodal models already deployed in Foundry",
        "Vision and Image Applications in Foundry: Interpreting visual data in prompts using multimodal models and generating new visual outputs",
        "Information Extraction with Azure Content Understanding: Using the tool within Foundry to extract complex data from documents, forms, images, audio, and video",
        "App Development with Content Understanding: Creating lightweight Python applications integrated with content extraction features",
        
        # --- BASE REQUIREMENTS ---
        "Technical Prerequisites: Essential Python programming syntax, software development techniques, and familiarity with the Azure ecosystem and resources"
    ]
}


# --------------------------------------------------------------------------- #
# RAG opcional (carregado so se a base vetorizada existir)
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# RAG opcional (FAISS + Sentence Transformers)
# --------------------------------------------------------------------------- #
_rag = {"ativo": False}

def carregar_rag():
    """Verifica se os arquivos do FAISS existem e ativa o RAG."""
    if os.path.exists(RAG_INDEX_PATH) and os.path.exists(CHUNKS_PATH):
        _rag["ativo"] = True
        print(f"[RAG] Base FAISS encontrada em: {RAG_INDEX_PATH}. RAG ATIVO.")
    else:
        _rag["ativo"] = False
        print("[RAG] Nenhuma base FAISS encontrada. Rodando sem RAG.")

def recuperar_contexto(consulta, k=3):
    """Busca os trechos mais relevantes na base vetorizada."""
    if not _rag.get("ativo"): 
        return ""
    
    try:
        index = faiss.read_index(RAG_INDEX_PATH)
        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            chunks = f.read().split("|||")
        
        vec = model.encode([consulta])
        D, I = index.search(np.array(vec).astype('float32'), k=k)
        
        return "\n\n".join([chunks[i] for i in I[0]])
    except Exception as e:
        print(f"[RAG] Erro ao recuperar contexto: {e}")
        return ""

def buscar_conteudo_web(idioma):
    urls = URLS_MICROSOFT.get(idioma, URLS_MICROSOFT["Português do Brasil"])
    agora = time.time()
    
    # Verifica o cache específico daquele idioma
    if _web_cache[idioma]["conteudo"] and (agora - _web_cache[idioma]["timestamp"]) < 3600:
        return _web_cache[idioma]["conteudo"]

    conteudo_agregado = []
    
    try:
        from bs4 import BeautifulSoup
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/130.0.0.0 Safari/537.36"
            )
        }
        
        for url in urls:
            try:
                resp = requests.get(url, headers=headers, timeout=30)
                if resp.status_code != 200:
                    continue

                soup = BeautifulSoup(resp.text, "html.parser")
                for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
                    tag.decompose()

                main = soup.find("main") or soup.find("article") or soup.find("body")
                texto = main.get_text(separator="\n", strip=True) if main else soup.get_text(separator="\n", strip=True)

                linhas = [l.strip() for l in texto.split("\n") if l.strip() and len(l.strip()) > 20]
                conteudo_agregado.append("\n".join(linhas))
                print(f"[WEB] Conteudo extraido de {url}")
            except Exception as e:
                print(f"[WEB] Falha ao acessar {url}: {e}")
                
        conteudo_final = "\n\n---\n\n".join(conteudo_agregado)

        if len(conteudo_final) > 12000:
            conteudo_final = conteudo_final[:12000] + "\n\n... (conteudo truncado)"

        _web_cache[idioma]["conteudo"] = conteudo_final
        _web_cache[idioma]["timestamp"] = agora
        return conteudo_final

    except ImportError:
        print("[WEB] beautifulsoup4 nao instalado. Rode: pip install beautifulsoup4")
        return ""

# --------------------------------------------------------------------------- #
# Historico (CSV) e controle de perguntas ja vistas
# --------------------------------------------------------------------------- #
def _normalizar(texto):
    return " ".join((texto or "").lower().split())


def garantir_csv():
    if not os.path.isfile(HISTORY_CSV):
        with open(HISTORY_CSV, "w", newline="", encoding="utf-8-sig") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()


def carregar_perguntas_vistas():
    """Popula o set de perguntas ja respondidas a partir do CSV (persistencia)."""
    if not os.path.isfile(HISTORY_CSV):
        return
    try:
        with open(HISTORY_CSV, "r", newline="", encoding="utf-8-sig") as f:
            for linha in csv.DictReader(f):
                p = linha.get("pergunta")
                if p:
                    _perguntas_vistas.add(_normalizar(p))
        print(f"[HIST] {len(_perguntas_vistas)} pergunta(s) ja respondidas carregadas do CSV.")
    except Exception as e:  # noqa: BLE001
        print(f"[HIST] Nao foi possivel ler o historico ({e}).")


def salvar_resposta(registro):
    """Grava uma resposta no CSV."""
    with _lock:
        garantir_csv()
        with open(HISTORY_CSV, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writerow({campo: registro.get(campo, "") for campo in CSV_FIELDS})
        _perguntas_vistas.add(_normalizar(registro.get("pergunta", "")))


def estatisticas():
    acertos = erros = 0
    if os.path.isfile(HISTORY_CSV):
        try:
            with open(HISTORY_CSV, "r", newline="", encoding="utf-8-sig") as f:
                for linha in csv.DictReader(f):
                    if str(linha.get("acertou", "")).lower() in ("1", "true", "sim"):
                        acertos += 1
                    else:
                        erros += 1
        except Exception:  # noqa: BLE001
            pass
    total = acertos + erros
    return {"acertos": acertos, "erros": erros, "total": total}

def obter_dashboard():
    erros_por_topico = defaultdict(int)
    ultimos_topicos = []
    acertos_por_rodada = []

    if os.path.isfile(HISTORY_CSV):
        try:
            with open(HISTORY_CSV, "r", encoding="utf-8-sig") as f:
                linhas = list(csv.DictReader(f))
                ultimos_topicos = [l.get("topico") for l in linhas[-10:] if l.get("topico")]

                # Agrupa o histórico a cada lote de 5 questões (1 rodada)
                for i in range(0, len(linhas), QUESTIONS_PER_BATCH):
                    lote = linhas[i : i + QUESTIONS_PER_BATCH]
                    acertos = sum(1 for l in lote if str(l.get("acertou", "")).lower() in ("1", "true", "sim"))
                    acertos_por_rodada.append(acertos)

                # Contabiliza erros para revisão
                for l in linhas:
                    if str(l.get("acertou", "")).lower() not in ("1", "true", "sim") and l.get("topico") != "AI-901":
                        erros_por_topico[l.get("topico", "Geral")] += 1
        except Exception as e:
            print(f"[HIST] Erro ao ler dashboard: {e}")

    topicos_revisar = sorted(erros_por_topico.items(), key=lambda x: x[1], reverse=True)[:3]
    
    return {
        "historico_rodadas": acertos_por_rodada[-15:], # Pega as últimas 15 rodadas para o gráfico
        "topicos_revisar": [{"topico": t[0], "erros": t[1]} for t in topicos_revisar],
        "ultimos_topicos": list(set(ultimos_topicos))
    }

# --------------------------------------------------------------------------- #
# Geracao de perguntas via DeepSeek V4 Flash
# --------------------------------------------------------------------------- #
def montar_prompt(evitar, contexto, usando_web=False, idioma="Português do Brasil", ultimos_topicos=[], lista_topicos_idioma=[], topicos_erro=[]):
    """Monta as mensagens (system + user) com regras severas de qualidade de prova."""
    
    topicos_disponiveis = [t for t in lista_topicos_idioma if not any(ut in t for ut in ultimos_topicos)]
    if len(topicos_disponiveis) < 5:
        topicos_disponiveis = lista_topicos_idioma 

    topicos_escolhidos = random.sample(topicos_disponiveis, k=min(5, len(topicos_disponiveis)))
    topicos_txt = "\n".join(f"- {t}" for t in topicos_escolhidos)

    # Evitar APENAS as últimas 10 perguntas (para não suprimir temas)
    evitar_amostra = evitar[-10:] if len(evitar) > 10 else evitar
    evitar_txt = "\n".join(f"- {p}" for p in evitar_amostra) if evitar_amostra else "(nenhuma ainda)"
    
    # Tópicos onde o usuário errou — para reforço direcionado
    bloco_erros = ""
    if topicos_erro:
        topicos_erro_txt = "\n".join(f"- {t}" for t in topicos_erro[:3])
        bloco_erros = f"\n🎯 TÓPICOS PARA REFORÇO (você errou questões sobre estes temas — dedique 1 das 5 questões a um deles):\n{topicos_erro_txt}\n"

    bloco_contexto = ""
    if contexto:
        rotulo = "CONTEÚDO OFICIAL DA PÁGINA DE CERTIFICAÇÃO" if usando_web else "MATERIAL DE ESTUDO"
        bloco_contexto = f"\n\n{rotulo}:\n\"\"\"\n{contexto}\n\"\"\""

    # --- NOVO: CHOQUE DE IDIOMA ---
    # Colocamos o aviso no próprio idioma alvo para "quebrar" a âncora do português
    alertas_idioma = {
        "Português do Brasil": "Gere todo o conteúdo das questões em Português do Brasil.",
        "English": "CRITICAL: You MUST write the questions, options, and explanations ENTIRELY IN ENGLISH, even though these instructions are in Portuguese."
    }
    alerta_forte = alertas_idioma.get(idioma, alertas_idioma["Português do Brasil"])

    # 4. System Prompt — especialista certificador fiel ao exame
    system = (
        "Você é um especialista certificador oficial da Microsoft que cria questões "
        "para o exame AI-901 (Azure AI Fundamentals). "
        "O exame AI-901 mede estas habilidades com os seguintes pesos:\n"
        "\n"
        "■ DOMÍNIOS DO EXAME AI-901:\n"
        "  1. Identificar conceitos e recursos de IA (15-20%)\n"
        "     - Workloads: IA Generativa, agentes autônomos, visão computacional, NLP, fala\n"
        "     - IA Responsável: 6 pilares (Imparcialidade, Confiabilidade, Privacidade, Inclusão, Transparência, Responsabilidade)\n"
        "     - Modelos Generativos: tokens, grounding, alucinações, engenharia de prompt\n"
        "  2. Implementar soluções de IA usando Microsoft Foundry (55-60%)\n"
        "     - Portal Foundry: playground, implantação de modelos, configuração (temperature, top_p)\n"
        "     - SDK Python do Foundry: apps de chat, clientes para agentes\n"
        "     - Agentes: criação e teste de single-agent no Foundry\n"
        "     - Prompts multimodais: voz, visão e imagem no Foundry\n"
        "     - Azure Content Understanding: extração de documentos, formulários, áudio, vídeo\n"
        "  3. Serviços de IA do Azure por domínio (20-25%)\n"
        "     - Visão Computacional: Azure AI Vision, Custom Vision, OCR, DALL-E, Face\n"
        "     - NLP: Azure AI Language (NER, sentimento, frases-chave, CLU, sumarização)\n"
        "     - Fala: Azure AI Speech (Speech-to-Text, Text-to-Speech, tradução)\n"
        "     - Document Intelligence: Form Recognizer, modelos pré-construídos\n"
        "     - IA Generativa: Azure OpenAI Service (GPT-4, fine-tuning, RAG)\n"
        "     - Knowledge Mining: Azure AI Search\n"
        "     - Content Safety: filtros de conteúdo\n"
        "\n"
        "REGRAS DE OURO PARA AS QUESTÕES:\n"
        "1. Crie questões CENÁRIO-BASED (\"Uma empresa precisa...\"), NUNCA questões puramente teóricas.\n"
        "2. 60% das questões devem cobrir Microsoft Foundry/prática (domínio 2 do exame).\n"
        "3. TODAS as 4 alternativas devem ter tamanho e estrutura IDÊNTICOS.\n"
        "4. A alternativa correta NUNCA deve ser mais longa ou explicativa que as erradas.\n"
        "5. Distratores DEVEM ser serviços reais do Azure (confunda o candidato com serviços plausíveis).\n"
        "6. NUNCA inclua justificativas dentro das opções. Use APENAS o campo 'explicacao'.\n"
        "7. A posição da resposta correta (A/B/C/D) deve variar aleatoriamente entre as questões.\n"
        "8. Use EXCLUSIVAMENTE serviços e conceitos oficiais do Azure/Microsoft Foundry.\n"
        f"9. IDIOMA: {alerta_forte}\n"
        "10. PRIORIZE o contexto fornecido pelo usuário como fonte PRIMÁRIA de conteúdo.\n"
        "    Se houver material de estudo no prompt, BASEIE-SE NELE para gerar as questões."
    )

    # 5. User Prompt — estruturado com tópicos e contexto RAG
    user = f"""Gere EXATAMENTE {QUESTIONS_PER_BATCH} questões de múltipla escolha no estilo oficial Microsoft AI-901.

📋 TÓPICOS PRIORITÁRIOS DESTA RODADA (use estes como base):
{topicos_txt}
{bloco_erros}
⚠️ ÚLTIMAS PERGUNTAS — NÃO REPITA NADA PARECIDO COM ISTO:
{evitar_txt}
{bloco_contexto}

📐 REGRAS DA RODADA:
- 3 questões devem ser CENÁRIO-BASED (situação real de empresa) e 2 podem ser conceituais diretas.
- Distribua entre os domínios do exame: ~3 sobre Foundry/prática, ~2 sobre conceitos/serviços.
- Alterne a posição da resposta correta (A, B, C, D) — NUNCA repita o mesmo índice.
- A explicação deve justificar POR QUE a correta está certa E POR QUE cada errada está errada.
- Use o CONTEXTO FORNECIDO como fonte primária. Se o contexto menciona um serviço, USE-O.

Responda APENAS com JSON (sem markdown, sem texto adicional):
{{"questions":[{{"topico":"...","pergunta":"...","opcoes":["A","B","C","D"],"indice_correto":0,"explicacao":"..."}}]}}"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def chamar_deepseek(messages, temperature=0.3):
    """Chama a API do DeepSeek V4 Flash com retry em falhas transitórias."""
    if not DEEPSEEK_API_KEY:
        raise RuntimeError(
            "Variavel de ambiente DEEPSEEK_API_KEY nao definida. "
            "Defina sua chave antes de iniciar o simulador."
        )
    payload = {
        "model": DEEPSEEK_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 4000,
        "response_format": {"type": "json_object"},
        "thinking": {"type": "disabled"},
    }
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }
    
    ultimo_erro = None
    for tentativa in range(3):
        try:
            resp = requests.post(DEEPSEEK_URL, headers=headers, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            # Valida que a resposta tem a estrutura esperada
            conteudo = data["choices"][0]["message"]["content"]
            print(f"[API] ✓ Resposta recebida ({len(conteudo)} caracteres).", flush=True)
            return conteudo
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout,
                requests.RequestException, KeyError, IndexError, ValueError) as e:
            ultimo_erro = e
            espera = (tentativa + 1) * 2  # 2s, 4s, 6s
            print(f"[API] ⚠ Tentativa {tentativa+1}/3 falhou: {type(e).__name__}: {str(e)[:120]}", flush=True)
            print(f"[API]    Retentando em {espera}s...", flush=True)
            time.sleep(espera)
    
    raise RuntimeError(f"API DeepSeek falhou após 3 tentativas. Último erro: {ultimo_erro}")


def gerar_perguntas(idioma="Português do Brasil"):
    """Gera um lote de perguntas inéditas (dedup contra _perguntas_vistas)."""
    # Envia apenas as últimas 10 como "evitar" para não suprimir temas
    evitar = sorted(_perguntas_vistas)[-10:]
    
    dash_data = obter_dashboard()
    ultimos_topicos = dash_data.get("ultimos_topicos", [])
    topicos_erro = [t["topico"] for t in dash_data.get("topicos_revisar", [])]

    usando_web = False
    contexto = ""
    lista_atual = TOPICOS_AI901.get(idioma, TOPICOS_AI901["Português do Brasil"])

    # 1) PRIORIDADE MÁXIMA: RAG com arquivos locais (docs/)
    if _rag.get("ativo"):
        consulta_rag = " ".join(random.sample(lista_atual, k=min(3, len(lista_atual))))
        contexto = recuperar_contexto(consulta_rag, k=4)

    # 2) FALLBACK: Web Scraping apenas se o RAG estiver desligado ou retornar vazio
    if not contexto and URLS_MICROSOFT:
        contexto_web = buscar_conteudo_web(idioma)
        if contexto_web:
            contexto = contexto_web
            usando_web = True

    # 3) Monta as mensagens para o prompt
    messages = montar_prompt(
        evitar=evitar, 
        contexto=contexto, 
        usando_web=usando_web, 
        idioma=idioma, 
        ultimos_topicos=ultimos_topicos,
        lista_topicos_idioma=lista_atual,
        topicos_erro=topicos_erro
    )
    
    # 4) Chama a API com retry + re-geração se < 5 questões válidas
    perguntas = []
    tentativas = 0
    max_tentativas = 3
    
    while len(perguntas) < QUESTIONS_PER_BATCH and tentativas < max_tentativas:
        tentativas += 1
        temp = 0.3 + (tentativas - 1) * 0.15  # 0.30 → 0.45 → 0.60 nas retentativas
        
        if tentativas > 1:
            print(f"[GERAÇÃO] Retentativa {tentativas}/{max_tentativas} — apenas {len(perguntas)}/{QUESTIONS_PER_BATCH} questões válidas. Temperatura: {temp:.2f}", flush=True)
        
        try:
            conteudo = chamar_deepseek(messages, temperature=temp)
        except Exception as e:
            print(f"[GERAÇÃO] ✗ Erro na chamada API (tentativa {tentativas}): {e}", flush=True)
            continue  # tenta de novo na próxima iteração
        
        # Parse robusto do JSON retornado
        try:
            parsed = json.loads(conteudo)
        except json.JSONDecodeError:
            inicio = conteudo.find("{")
            fim = conteudo.rfind("}")
            if inicio == -1 or fim == -1:
                print(f"[GERAÇÃO] ⚠ JSON inválido na tentativa {tentativas}. Retentando...", flush=True)
                continue
            try:
                parsed = json.loads(conteudo[inicio:fim + 1])
            except json.JSONDecodeError:
                print(f"[GERAÇÃO] ⚠ JSON inválido mesmo após limpeza na tentativa {tentativas}.", flush=True)
                continue
        
        brutas = parsed.get("questions", []) if isinstance(parsed, dict) else []
        print(f"[GERAÇÃO] {len(brutas)} questões recebidas do modelo na tentativa {tentativas}.", flush=True)
        
        for q in brutas:
            pergunta = (q.get("pergunta") or "").strip()
            opcoes = q.get("opcoes") or []
            idx = q.get("indice_correto")
            explicacao = (q.get("explicacao") or "").strip()
            topico = (q.get("topico") or "AI-901").strip()
            
            # Validações básicas
            if not pergunta or not isinstance(opcoes, list) or len(opcoes) != 4:
                continue
            if not isinstance(idx, int) or idx < 0 or idx > 3:
                continue
            if _normalizar(pergunta) in _perguntas_vistas:
                continue  # dedup absoluto
            
            # Já temos 5? Para — não acumula mais que o necessário
            if len(perguntas) >= QUESTIONS_PER_BATCH:
                break
            
            opcoes = [str(o).strip() for o in opcoes]
            perguntas.append({
                "topico": topico,
                "pergunta": pergunta,
                "opcoes": opcoes,
                "indice_correto": idx,
                "explicacao": explicacao,
            })
            _perguntas_vistas.add(_normalizar(pergunta))
    
    if tentativas > 1 and len(perguntas) == QUESTIONS_PER_BATCH:
        print(f"[GERAÇÃO] ✓ Sucesso após {tentativas} tentativa(s) — {len(perguntas)} questões válidas.", flush=True)
    elif len(perguntas) < QUESTIONS_PER_BATCH:
        print(f"[GERAÇÃO] ⚠ Apenas {len(perguntas)}/{QUESTIONS_PER_BATCH} questões após {max_tentativas} tentativas.", flush=True)
    
    return perguntas


# --------------------------------------------------------------------------- #
# Rotas
# --------------------------------------------------------------------------- #
@app.route("/")
def index():
    fonte = "nenhuma"
    
    # Simplificamos: se a lista de URLs existe, a fonte web está ativa
    if URLS_MICROSOFT:
        fonte = "web"
    elif _rag.get("ativo"):
        fonte = "rag"
        
    return render_template("index.html", fonte=fonte, exame=EXAME)


@app.route("/api/dashboard")
def api_dashboard():
    return jsonify(obter_dashboard())

@app.route("/api/questions")
def api_questions():
    # Pega o idioma selecionado no frontend
    idioma = request.args.get("idioma", "Português do Brasil")
    print(f"[FLASK] Requisição de perguntas — idioma: {idioma}", flush=True)
    try:
        perguntas = gerar_perguntas(idioma=idioma)
        if not perguntas:
            print(f"[FLASK] ✗ Nenhuma pergunta gerada. RAG ativo: {_rag.get('ativo')}, Web: {bool(URLS_MICROSOFT)}", flush=True)
            return jsonify({
                "erro": "Nenhuma pergunta nova foi gerada após 3 tentativas. "
                        "O modelo pode estar sobrecarregado. Tente novamente em alguns segundos."
            }), 502
        
        print(f"[FLASK] ✓ {len(perguntas)} perguntas enviadas ao frontend.", flush=True)
        fonte_usada = "web" if URLS_MICROSOFT else ("rag" if _rag.get("ativo") else "nenhuma")
        
        return jsonify({
            "questions": perguntas, 
            "fonte": fonte_usada
        })
    except requests.HTTPError as e:
        detalhe = ""
        try:
            detalhe = e.response.text[:300]
        except Exception:
            pass
        print(f"[FLASK] ✗ HTTPError da API: {e}. Detalhe: {detalhe}", flush=True)
        return jsonify({"erro": f"Erro da API DeepSeek: {e}. {detalhe}"}), 502
    except Exception as e:
        print(f"[FLASK] ✗ Erro inesperado: {type(e).__name__}: {e}", flush=True)
        return jsonify({"erro": f"Erro interno: {type(e).__name__}: {str(e)[:200]}"}), 500


@app.route("/api/answer", methods=["POST"])
def api_answer():
    dados = request.get_json(force=True, silent=True) or {}
    opcoes = dados.get("opcoes") or ["", "", "", ""]
    idx_correto = dados.get("indice_correto", -1)
    idx_usuario = dados.get("resposta_usuario", -1)

    try:
        acertou = int(idx_usuario) == int(idx_correto)
    except (TypeError, ValueError):
        acertou = False

    def safe(i):
        return opcoes[i] if isinstance(opcoes, list) and 0 <= i < len(opcoes) else ""

    registro = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "topico": dados.get("topico", ""),
        "pergunta": dados.get("pergunta", ""),
        "opcao_a": safe(0),
        "opcao_b": safe(1),
        "opcao_c": safe(2),
        "opcao_d": safe(3),
        "correta": safe(idx_correto) if isinstance(idx_correto, int) else "",
        "resposta_usuario": safe(idx_usuario) if isinstance(idx_usuario, int) else "",
        "acertou": "1" if acertou else "0",
        "explicacao": dados.get("explicacao", ""),
    }
    salvar_resposta(registro)
    return jsonify({"ok": True, "acertou": acertou, "stats": estatisticas()})


@app.route("/api/stats")
def api_stats():
    return jsonify(estatisticas())


# --------------------------------------------------------------------------- #
# Inicializacao
# --------------------------------------------------------------------------- #
def inicializar():
    garantir_csv()
    carregar_perguntas_vistas()
    carregar_rag()
    
    # Atualizado para a nova lista de URLs
    if URLS_MICROSOFT:
        print(f"[WEB] URLs da certificacao configuradas: {len(URLS_MICROSOFT)} link(s)")
        
    if not DEEPSEEK_API_KEY:
        print("\n[AVISO] DEEPSEEK_API_KEY nao definida. A geracao de perguntas vai falhar.")
        print("        Defina a chave e reinicie:")
        print('        PowerShell:  $env:DEEPSEEK_API_KEY="sk-sua-chave"')
        print("        CMD:         set DEEPSEEK_API_KEY=sk-sua-chave\n")

if __name__ == "__main__":
    inicializar()
    print(f"Simulador {EXAME.upper()} — ")
    print("Abra http://127.0.0.1:5000 no navegador.")
    app.run(host="127.0.0.1", port=5000, debug=False)