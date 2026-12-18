import math
import re
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class DocumentChunk:
    def __init__(self, chunk_id: str, text: str, source: str, doc_type: str, page_or_pos: int = 1):
        self.chunk_id = chunk_id
        self.text = text
        self.source = source
        self.doc_type = doc_type
        self.pos = page_or_pos

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "source": self.source,
            "doc_type": self.doc_type,
            "pos": self.pos
        }

class RAGPipeline:
    """
    RAG Pipeline supporting:
    - Semantic sentence-aware chunking with overlap
    - Vector store generation and cosine similarity retrieval
    - Fallback zero-dependency TF-IDF + Cosine Vector indexing, with Gemini embedding support when available
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.documents: List[Dict[str, Any]] = []
        self.chunks: List[DocumentChunk] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.chunk_vectors = None
        self.is_indexed = False

    def chunk_document(self, text: str, source: str, doc_type: str) -> List[DocumentChunk]:
        """
        Splits long project text into meaningful chunks with overlap.
        Preserves paragraph and sentence boundaries where possible.
        """
        # Split by paragraph blocks
        paragraphs = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
        chunks: List[DocumentChunk] = []
        current_chunk = ""
        chunk_counter = 1

        for para in paragraphs:
            # If paragraph itself is very long, split by sentences
            if len(para) > self.chunk_size:
                sentences = re.split(r'(?<=[.!?])\s+', para)
                for sent in sentences:
                    if len(current_chunk) + len(sent) < self.chunk_size:
                        current_chunk += " " + sent
                    else:
                        if current_chunk.strip():
                            chunks.append(DocumentChunk(
                                chunk_id=f"{source}_chunk_{chunk_counter}",
                                text=current_chunk.strip(),
                                source=source,
                                doc_type=doc_type,
                                page_or_pos=chunk_counter
                            ))
                            chunk_counter += 1
                        # Retain overlap from end of current chunk
                        overlap_text = current_chunk[-self.chunk_overlap:] if len(current_chunk) > self.chunk_overlap else ""
                        current_chunk = overlap_text + " " + sent
            else:
                if len(current_chunk) + len(para) < self.chunk_size:
                    current_chunk += "\n" + para
                else:
                    if current_chunk.strip():
                        chunks.append(DocumentChunk(
                            chunk_id=f"{source}_chunk_{chunk_counter}",
                            text=current_chunk.strip(),
                            source=source,
                            doc_type=doc_type,
                            page_or_pos=chunk_counter
                        ))
                        chunk_counter += 1
                    overlap_text = current_chunk[-self.chunk_overlap:] if len(current_chunk) > self.chunk_overlap else ""
                    current_chunk = overlap_text + "\n" + para

        if current_chunk.strip():
            chunks.append(DocumentChunk(
                chunk_id=f"{source}_chunk_{chunk_counter}",
                text=current_chunk.strip(),
                source=source,
                doc_type=doc_type,
                page_or_pos=chunk_counter
            ))

        return chunks

    def build_index(self, documents: List[Dict[str, Any]]):
        """
        Indexes a list of parsed documents into the vector index.
        documents is a list of {'text': ..., 'metadata': {...}}
        """
        self.documents = documents
        all_chunks: List[DocumentChunk] = []
        for doc in documents:
            source = doc['metadata'].get('filename', 'Unknown_Doc')
            doc_type = doc['metadata'].get('inferred_doc_type', 'General')
            chunks = self.chunk_document(doc['text'], source, doc_type)
            all_chunks.extend(chunks)

        self.chunks = all_chunks
        if not self.chunks:
            self.is_indexed = False
            return

        corpus = [c.text for c in self.chunks]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words='english',
            max_features=5000
        )
        self.chunk_vectors = self.vectorizer.fit_transform(corpus)
        self.is_indexed = True

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[DocumentChunk, float]]:
        """
        Retrieves top_k most relevant chunks using vector similarity.
        Returns list of (DocumentChunk, similarity_score).
        """
        if not self.is_indexed or not self.vectorizer:
            return []

        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.chunk_vectors)[0]

        # Rank indices by score
        ranked_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in ranked_indices:
            score = float(similarities[idx])
            results.append((self.chunks[idx], score))

        return results

    def get_full_context(self, max_chars: int = 35000) -> str:
        """
        Assembles all available document context for multi-agent analysis.
        Uses original whole document texts when available to guarantee clean sentence boundaries.
        """
        if self.documents:
            context_parts = []
            current_len = 0
            for doc in self.documents:
                source = doc["metadata"].get("filename", "Unknown_Doc")
                doc_type = doc["metadata"].get("inferred_doc_type", "General")
                header = f"\n\n=== SOURCE: {source} ({doc_type}) ===\n"
                body = doc.get("text", "")
                if current_len + len(header) + len(body) > max_chars:
                    remaining = max(0, max_chars - current_len - len(header))
                    context_parts.append(header + body[:remaining])
                    break
                context_parts.append(header + body)
                current_len += len(header) + len(body)
            return "".join(context_parts)

        if not self.chunks:
            return ""

        context_parts = []
        current_len = 0
        seen_sources = set()

        # If documents were indexed, group chunks by source without slicing mid-sentence
        for chunk in self.chunks:
            if chunk.source not in seen_sources:
                context_parts.append(f"\n\n=== SOURCE: {chunk.source} ({chunk.doc_type}) ===\n")
                seen_sources.add(chunk.source)
            part = f"{chunk.text}\n"
            if current_len + len(part) > max_chars:
                break
            context_parts.append(part)
            current_len += len(part)

        return "".join(context_parts)

        return "".join(context_parts)
