import os
import requests
from bs4 import BeautifulSoup

# ===========================================================================
# URLs oficiais de estudo do AI-901 (Microsoft Learn) — PT-BR + EN
# Organizadas por domínio do exame para cobertura completa do RAG.
# ===========================================================================
URLS_ESTUDO = [
    # --- Guias oficiais e estrutura do exame ---
    "https://learn.microsoft.com/pt-br/credentials/certifications/resources/study-guides/ai-901",
    "https://learn.microsoft.com/en-us/credentials/certifications/resources/study-guides/ai-901",

    # --- Conceitos fundamentais de IA ---
    "https://learn.microsoft.com/pt-br/training/paths/ai-concepts/",
    "https://learn.microsoft.com/en-us/training/paths/ai-concepts/",

    # --- IA Generativa e Azure OpenAI Service ---
    "https://learn.microsoft.com/pt-br/azure/ai-services/openai/overview",
    "https://learn.microsoft.com/en-us/azure/ai-services/openai/overview",
    "https://learn.microsoft.com/pt-br/azure/ai-services/openai/concepts/models",
    "https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/models",

    # --- Engenharia de Prompt ---
    "https://learn.microsoft.com/pt-br/azure/ai-services/openai/concepts/prompt-engineering",
    "https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/prompt-engineering",

    # --- RAG e grounding ---
    "https://learn.microsoft.com/pt-br/azure/ai-services/openai/concepts/use-your-data",
    "https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/use-your-data",

    # --- Azure AI Foundry (antigo AI Studio) ---
    "https://learn.microsoft.com/pt-br/azure/ai-studio/what-is-ai-studio",
    "https://learn.microsoft.com/en-us/azure/ai-studio/what-is-ai-studio",

    # --- Agentes de IA ---
    "https://learn.microsoft.com/pt-br/training/paths/get-started-ai-apps-agents/",
    "https://learn.microsoft.com/en-us/training/paths/get-started-ai-apps-agents/",

    # --- Visão Computacional ---
    "https://learn.microsoft.com/pt-br/azure/ai-services/computer-vision/overview",
    "https://learn.microsoft.com/en-us/azure/ai-services/computer-vision/overview",
    "https://learn.microsoft.com/pt-br/azure/ai-services/computer-vision/overview-image-analysis",
    "https://learn.microsoft.com/en-us/azure/ai-services/computer-vision/overview-image-analysis",

    # --- OCR e Document Intelligence ---
    "https://learn.microsoft.com/pt-br/azure/ai-services/document-intelligence/overview",
    "https://learn.microsoft.com/en-us/azure/ai-services/document-intelligence/overview",

    # --- Processamento de Linguagem Natural (NLP) ---
    "https://learn.microsoft.com/pt-br/azure/ai-services/language-service/overview",
    "https://learn.microsoft.com/en-us/azure/ai-services/language-service/overview",
    "https://learn.microsoft.com/pt-br/azure/ai-services/language-service/sentiment-opinion-mining/overview",
    "https://learn.microsoft.com/pt-br/azure/ai-services/language-service/named-entity-recognition/overview",

    # --- Fala (Speech) ---
    "https://learn.microsoft.com/pt-br/azure/ai-services/speech-service/overview",
    "https://learn.microsoft.com/en-us/azure/ai-services/speech-service/overview",

    # --- Content Understanding (extração multimodal) ---
    "https://learn.microsoft.com/pt-br/azure/ai-services/content-understanding/overview",
    "https://learn.microsoft.com/en-us/azure/ai-services/content-understanding/overview",

    # --- IA Responsável ---
    "https://learn.microsoft.com/pt-br/azure/machine-learning/concept-responsible-ai",
    "https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai",

    # --- Azure AI Search (Knowledge Mining) ---
    "https://learn.microsoft.com/pt-br/azure/search/search-what-is-azure-search",
    "https://learn.microsoft.com/en-us/azure/search/search-what-is-azure-search",

    # --- Content Safety ---
    "https://learn.microsoft.com/pt-br/azure/ai-services/content-safety/overview",
    "https://learn.microsoft.com/en-us/azure/ai-services/content-safety/overview",
]

def baixar_e_limpar_textos():
    # Cria a pasta docs se não existir
    if not os.path.exists("docs"):
        os.makedirs("docs")
        
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
    }

    print(f"Iniciando extração de {len(URLS_ESTUDO)} URLs da Microsoft Learn...\n")
    
    sucessos = 0
    falhas = 0
    
    for i, url in enumerate(URLS_ESTUDO):
        try:
            print(f"[{i+1}/{len(URLS_ESTUDO)}] Baixando: {url}")
            resp = requests.get(url, headers=headers, timeout=20)
            
            if resp.status_code != 200:
                print(f"  ⚠ Status {resp.status_code} — pulando.\n")
                falhas += 1
                continue
                
            # Parseia o HTML
            soup = BeautifulSoup(resp.text, "html.parser")
            
            # Remove lixo: menus, rodapés, scripts, css
            for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
                tag.decompose()
                
            # Foca no conteúdo principal (a Microsoft costuma usar a tag <main>)
            main_content = soup.find("main") or soup.find("article") or soup.body
            texto = main_content.get_text(separator="\n", strip=True)
            
            # Remove linhas muito curtas (ex: botões soltos)
            linhas = [linha for linha in texto.split("\n") if len(linha.strip()) > 30]
            texto_limpo = "\n\n".join(linhas)
            
            # Salva com numeração zero-padded (ex: microsoft_learn_01.txt)
            nome_arquivo = f"docs/microsoft_learn_{i+1:02d}.txt"
            with open(nome_arquivo, "w", encoding="utf-8") as f:
                f.write(texto_limpo)
                
            print(f"  ✓ Salvo: {nome_arquivo} ({len(texto_limpo)} caracteres)\n")
            sucessos += 1
            
        except Exception as e:
            print(f"  ✗ Falha: {e}\n")
            falhas += 1

    print(f"{'='*60}")
    print(f"Concluído! {sucessos} sucessos, {falhas} falhas de {len(URLS_ESTUDO)} URLs.")

if __name__ == "__main__":
    baixar_e_limpar_textos()
    print("\nProcesso concluído! Agora você pode rodar o seu vectorizator.py")