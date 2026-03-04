from langchain.text_splitter import RecursiveCharacterTextSplitter, CharacterTextSplitter
from typing import List, Dict, Any

class DataIngestor:
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def recursive_chunking(self, text: str) -> List[str]:
        # Recommended for general structured docs
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )
        return splitter.split_text(text)

    def fixed_chunking(self, text: str) -> List[str]:
        # Simple fixed-size chunks
        splitter = CharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
        return splitter.split_text(text)

    def semantic_chunking(self, text: str):
        # Placeholder for AI-driven semantic chunking (e.g., using LLM or Embeddings)
        # In practice, this would split by sentence similarity.
        # We'll stick to Recursive as it's the more production-stable baseline.
        return self.recursive_chunking(text)
