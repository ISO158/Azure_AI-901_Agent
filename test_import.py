try:
    import numpy
    print("NumPy carregado com sucesso!")
    import torch
    print("PyTorch carregado com sucesso!")
    from sentence_transformers import SentenceTransformer
    print("SentenceTransformers carregado com sucesso!")
except Exception as e:
    print(f"ERRO CRÍTICO NA IMPORTAÇÃO: {e}")