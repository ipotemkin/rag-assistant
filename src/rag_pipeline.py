"""
Основной RAG pipeline.
Управляет потоком: запрос -> кеш -> vector search -> LLM -> ответ -> кеш.
"""

from pathlib import Path
from typing import Any, Dict, List

from config import (
    DEFAULT_CACHE_DB,
    DEFAULT_DATA_FILE,
    create_openai_client,
    ensure_data_dirs,
    get_chat_model,
    require_api_key,
)
from rag_cache import RAGCache
from vector_store import VectorStore


class RAGPipeline:
    """Основной pipeline для RAG системы через ProxyAPI."""

    def __init__(
        self,
        collection_name: str = "rag_collection",
        cache_db_path: str | Path | None = None,
        data_file: str | Path | None = None,
        model: str | None = None,
    ):
        """
        Инициализация RAG pipeline.

        Args:
            collection_name: имя коллекции в ChromaDB
            cache_db_path: путь к базе данных кеша
            data_file: путь к файлу с документами
            model: модель для генерации ответов (ProxyAPI)
        """
        ensure_data_dirs()
        require_api_key()

        self.model = model or get_chat_model()
        self.openai_client = create_openai_client()

        data_path = Path(data_file or DEFAULT_DATA_FILE)

        print("Инициализация векторного хранилища...")
        self.vector_store = VectorStore(collection_name=collection_name)

        if self.vector_store.collection.count() == 0:
            print(f"Загрузка документов из {data_path}...")
            self.vector_store.load_documents(str(data_path))

        db_path = Path(cache_db_path or DEFAULT_CACHE_DB)
        print("Инициализация кеша...")
        self.cache = RAGCache(db_path=db_path)

        print("RAG Pipeline инициализирован (ProxyAPI)")

    def _create_prompt(
        self,
        query: str,
        context_docs: List[Dict[str, Any]],
    ) -> str:
        """
        Создание промпта для LLM с контекстом.

        Args:
            query: вопрос пользователя
            context_docs: релевантные документы из векторного хранилища

        Returns:
            сформированный промпт
        """
        context_parts = []
        for i, doc in enumerate(context_docs, 1):
            context_parts.append(f"Документ {i}:\n{doc['text']}\n")

        context = "\n".join(context_parts)

        return f"""Ты - полезный AI ассистент. Ответь на вопрос \
пользователя на основе предоставленного контекста.

Контекст:
{context}

Вопрос: {query}

Инструкции:
- Отвечай только на основе предоставленного контекста
- Если в контексте нет информации для ответа, скажи об этом
- Будь точным и кратким
- Отвечай на русском языке

Ответ:"""

    def _generate_answer(self, prompt: str) -> str:
        """
        Генерация ответа через ProxyAPI.

        Args:
            prompt: промпт для модели

        Returns:
            сгенерированный ответ
        """
        response = self.openai_client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Ты - полезный AI ассистент, который отвечает "
                        "на вопросы на основе предоставленного контекста."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=500,
        )

        return response.choices[0].message.content.strip()

    def query(
        self,
        user_query: str,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """
        Основной метод для обработки запроса пользователя.

        Поток:
        1. Проверка кеша
        2. Если в кеше нет — поиск в векторном хранилище
        3. Формирование промпта с контекстом
        4. Генерация ответа через LLM API
        5. Сохранение в кеш

        Args:
            user_query: запрос пользователя
            use_cache: использовать ли кеш

        Returns:
            словарь с ответом и метаданными
        """
        print(f"\n{'='*60}")
        print(f"Запрос: {user_query}")
        print(f"{'='*60}")

        if use_cache:
            print("[*] Проверка кеша...")
            cached_result = self.cache.get(user_query)

            if cached_result:
                print("[+] Ответ найден в кеше")
                return {
                    "query": user_query,
                    "answer": cached_result["answer"],
                    "from_cache": True,
                    "context_docs": cached_result.get("context"),
                    "cached_at": cached_result.get("created_at"),
                }
            print("[-] Ответ не найден в кеше")

        print("[*] Поиск релевантных документов...")
        context_docs = self.vector_store.search(user_query, top_k=3)
        print(f"[+] Найдено {len(context_docs)} релевантных документов")

        print("[*] Формирование промпта...")
        prompt = self._create_prompt(user_query, context_docs)

        print(f"[*] Генерация ответа ({self.model})...")
        answer = self._generate_answer(prompt)
        print("[+] Ответ получен от API")

        if use_cache:
            print("[*] Сохранение в кеш...")
            context_for_cache = [doc["text"] for doc in context_docs]
            self.cache.set(user_query, answer, context_for_cache)
            print("[+] Сохранено в кеш")

        return {
            "query": user_query,
            "answer": answer,
            "from_cache": False,
            "context_docs": context_docs,
            "model": self.model,
            "mode": "ProxyAPI",
        }

    def get_stats(self) -> Dict[str, Any]:
        """
        Получение статистики системы.

        Returns:
            словарь со статистикой
        """
        return {
            "vector_store": self.vector_store.get_collection_stats(),
            "cache": self.cache.get_stats(),
            "model": self.model,
            "mode": "ProxyAPI",
        }


if __name__ == "__main__":
    import sys

    try:
        pipeline = RAGPipeline()

        test_queries = [
            "Что такое машинное обучение?",
            "Что такое RAG?",
            "Как работают трансформеры?",
        ]

        for query in test_queries:
            result = pipeline.query(query)
            print(f"\n{'='*60}")
            print(f"Вопрос: {result['query']}")
            print(f"Из кеша: {result['from_cache']}")
            print(f"Ответ: {result['answer']}")
            print(f"{'='*60}\n")

        print("\n--- Повторный запрос ---")
        result = pipeline.query(test_queries[0])
        print(f"Из кеша: {result['from_cache']}")

        stats = pipeline.get_stats()
        print(f"\nСтатистика системы:")
        print(f"Векторное хранилище: {stats['vector_store']}")
        print(f"Кеш: {stats['cache']}")
        print(f"Режим: {stats['mode']}")

    except Exception as e:
        print(f"Ошибка: {e}")
        sys.exit(1)
