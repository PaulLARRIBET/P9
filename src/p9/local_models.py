"""Embeddings Hugging Face locaux et génération Mistral via Ollama."""
import os
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings


class E5Embeddings(HuggingFaceEmbeddings):
    """Préfixes de recherche requis par multilingual-e5, y compris en français."""

    def embed_documents(self, texts):
        return super().embed_documents(["passage: " + text for text in texts])

    def embed_query(self, text):
        return super().embed_documents(["query: " + text])[0]


def local_embeddings(model=None):
    return E5Embeddings(
        model_name=model or os.getenv('HF_EMBED_MODEL', 'intfloat/multilingual-e5-small'),
        model_kwargs={'device': os.getenv('HF_EMBED_DEVICE', 'cpu')},
        encode_kwargs={'normalize_embeddings': True, 'batch_size': 32},
    )


def local_chat():
    return ChatOllama(
        model=os.getenv('OLLAMA_CHAT_MODEL', 'mistral'),
        base_url=os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434'),
        temperature=0,
        num_ctx=8192,
    )


if __name__ == '__main__':
    from dotenv import load_dotenv
    load_dotenv()
    print(local_chat().invoke('Réponds en français en une phrase : à quoi sert un assistant culturel ?').content)
