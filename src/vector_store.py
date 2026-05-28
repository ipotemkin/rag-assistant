"""
Модуль работы с векторным хранилищем ChromaDB.
Обрабатывает загрузку документов, chunking и поиск по векторам.
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, List

import chromadb
from openai import OpenAI

from config import (
    CHROMA_DIR,
    create_openai_client,
    ensure_db_dir,
    get_embedding_model,
    require_api_key,
)

CHUNK_SIZE = 500
OVERLAP = 100


class VectorStore:
    """Векторное хранилище на основе ChromaDB."""

    def __init__(
        self,
        collection_name: str = "rag_collection",
        persist_directory: str | Path | None = None,
    ):
        """
        Инициализация векторного хранилища.

        Args:
            collection_name: имя коллекции в ChromaDB
            persist_directory: директория для хранения данных
        """
        ensure_db_dir()
        require_api_key()

        self.collection_name = collection_name
        self.persist_directory = Path(
            persist_directory or CHROMA_DIR
        )
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )

        try:
            self.collection = self.client.get_collection(
                name=collection_name
            )
            print(
                f"Коллекция '{collection_name}' загружена. "
                f"Документов: {self.collection.count()}"
            )
        except Exception:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            print(f"Создана новая коллекция '{collection_name}'")

        self.embedding_model = get_embedding_model()
        self.openai_client: OpenAI = create_openai_client()

    def _chunk_text(
        self,
        text: str,
        chunk_size: int = CHUNK_SIZE,
        overlap: int = OVERLAP,
    ) -> List[str]:
        """
        Умное разбиение текста на чанки с учётом семантики.

        Стратегия:
        1. Приоритет абзацам (разделение по \\n\\n)
        2. Разбиение длинных абзацев по предложениям
        3. Сохранение контекста через overlap
        4. Учёт минимального и максимального размера чанка

        Args:
            text: исходный текст
            chunk_size: целевой размер чанка в символах
            overlap: размер перекрытия между чанками

        Returns:
            список чанков
        """
        paragraphs = text.split("\n\n")

        chunks: List[str] = []
        current_chunk = ""

        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue

            if len(current_chunk) + len(paragraph) + 2 <= chunk_size:
                if current_chunk:
                    current_chunk += "\n\n" + paragraph
                else:
                    current_chunk = paragraph

            elif current_chunk:
                chunks.append(current_chunk)
                overlap_text = self._get_overlap_text(
                    current_chunk,
                    overlap,
                )
                current_chunk = (
                    overlap_text + "\n\n" + paragraph
                    if overlap_text
                    else paragraph
                )

            else:
                if len(paragraph) > chunk_size:
                    sentence_chunks = self._split_long_paragraph(
                        paragraph,
                        chunk_size,
                        overlap,
                    )

                    if sentence_chunks:
                        chunks.extend(sentence_chunks[:-1])
                        current_chunk = sentence_chunks[-1]
                else:
                    current_chunk = paragraph

        if current_chunk:
            chunks.append(current_chunk)

        return [chunk for chunk in chunks if len(chunk) >= 50]

    def _get_overlap_text(self, text: str, overlap_size: int) -> str:
        """
        Получение текста для overlap из конца предыдущего чанка.

        Пытается взять целые предложения.

        Args:
            text: текст для извлечения overlap
            overlap_size: желаемый размер overlap

        Returns:
            текст overlap
        """
        if len(text) <= overlap_size:
            return text

        overlap_candidate = text[-overlap_size:]
        sentence_starts = [". ", "! ", "? ", "\n"]
        best_start = 0

        for delimiter in sentence_starts:
            pos = overlap_candidate.find(delimiter)
            if pos != -1 and pos > best_start:
                best_start = pos + len(delimiter)

        if best_start > 0:
            return overlap_candidate[best_start:].strip()

        return overlap_candidate.strip()

    def _split_long_paragraph(
        self,
        paragraph: str,
        chunk_size: int,
        overlap: int,
    ) -> List[str]:
        """
        Разбиение длинного абзаца на чанки по предложениям.

        Args:
            paragraph: абзац для разбиения
            chunk_size: целевой размер чанка
            overlap: размер перекрытия

        Returns:
            список чанков
        """
        sentences = re.split(r"([.!?]+\s+)", paragraph)

        full_sentences: List[str] = []
        for i in range(0, len(sentences) - 1, 2):
            if i + 1 < len(sentences):
                full_sentences.append(sentences[i] + sentences[i + 1])
            else:
                full_sentences.append(sentences[i])

        if len(sentences) % 2 == 1:
            full_sentences.append(sentences[-1])

        chunks: List[str] = []
        current_chunk = ""

        for sentence in full_sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if len(current_chunk) + len(sentence) + 1 <= chunk_size:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                    overlap_text = self._get_overlap_text(
                        current_chunk,
                        overlap,
                    )
                    if overlap_text:
                        current_chunk = overlap_text + " " + sentence
                    else:
                        current_chunk = sentence
                else:
                    current_chunk = sentence

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def load_documents(self, file_path: str) -> None:
        """
        Загрузка документов из файла в векторное хранилище.

        Args:
            file_path: путь к файлу с документами
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Файл {file_path} не найден")

        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        chunks = self._chunk_text(text)
        print(f"Текст разбит на {len(chunks)} чанков")

        if self.collection.count() > 0:
            print("Документы уже загружены в коллекцию")
            return

        documents: List[str] = []
        ids: List[str] = []
        embeddings: List[List[float]] = []

        for i, chunk in enumerate(chunks):
            embedding = self._create_embedding(chunk)

            documents.append(chunk)
            ids.append(f"doc_{i}")
            embeddings.append(embedding)

            if (i + 1) % 10 == 0:
                print(f"Обработано {i + 1}/{len(chunks)} чанков")

        self.collection.add(
            documents=documents,
            embeddings=embeddings,
            ids=ids,
        )

        print(
            f"Загружено {len(chunks)} документов "
            f"в коллекцию '{self.collection_name}'"
        )

    def _create_embedding(self, text: str) -> List[float]:
        """
        Создание векторного представления текста через ProxyAPI.

        Args:
            text: текст для векторизации

        Returns:
            вектор embeddings
        """
        response = self.openai_client.embeddings.create(
            input=text,
            model=self.embedding_model,
        )
        return response.data[0].embedding

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Поиск релевантных документов по запросу.

        Args:
            query: текст запроса
            top_k: количество документов для возврата

        Returns:
            список документов с метаданными
        """
        query_embedding = self._create_embedding(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )

        documents: List[Dict[str, Any]] = []
        if results["documents"] and len(results["documents"]) > 0:
            for i in range(len(results["documents"][0])):
                documents.append({
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "distance": (
                        results["distances"][0][i]
                        if "distances" in results
                        else None
                    ),
                })

        return documents

    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Получение статистики коллекции.

        Returns:
            словарь со статистикой
        """
        return {
            "name": self.collection_name,
            "count": self.collection.count(),
            "persist_directory": str(self.persist_directory),
        }


if __name__ == "__main__":
    import sys

    from config import DEFAULT_DATA_FILE, load_env

    load_env()

    try:
        require_api_key()
    except ValueError:
        print("Ошибка: установите OPENAI_API_KEY в .env")
        sys.exit(1)

    vector_store = VectorStore(collection_name="test_collection")

    data_file = str(DEFAULT_DATA_FILE)
    if os.path.exists(data_file):
        vector_store.load_documents(data_file)

    results = vector_store.search(
        "Что такое машинное обучение?",
        top_k=3,
    )
    print("\nРезультаты поиска:")
    for i, doc in enumerate(results, 1):
        print(f"\n{i}. {doc['text'][:200]}...")
        print(f"   Distance: {doc['distance']}")

    stats = vector_store.get_collection_stats()
    print(f"\nСтатистика: {stats}")
