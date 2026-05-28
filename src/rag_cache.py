"""
Модуль кеширования для RAG ассистента.
Использует SQLite для хранения пар вопрос-ответ с временными метками.
"""

import hashlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


class RAGCache:
    """Кеш для хранения результатов RAG запросов."""

    def __init__(self, db_path: str | Path):
        """
        Инициализация кеша.

        Args:
            db_path: путь к файлу базы данных SQLite
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        """Создание таблицы кеша, если она не существует."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS cache (
                query_hash TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                answer TEXT NOT NULL,
                context TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()
        conn.close()

    def _get_query_hash(self, query: str) -> str:
        """
        Вычисление хеша запроса для использования как ключ кеша.

        Args:
            query: текст запроса

        Returns:
            SHA-256 хеш запроса
        """
        normalized = " ".join(query.lower().strip().split())
        return hashlib.sha256(normalized.encode()).hexdigest()

    def get(self, query: str) -> Optional[Dict[str, Any]]:
        """
        Получение ответа из кеша.

        Args:
            query: текст запроса

        Returns:
            словарь с ответом и метаданными, или None если не найдено
        """
        query_hash = self._get_query_hash(query)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT query, answer, context, created_at
            FROM cache
            WHERE query_hash = ?
        """, (query_hash,))

        result = cursor.fetchone()
        conn.close()

        if result:
            return {
                "query": result[0],
                "answer": result[1],
                "context": json.loads(result[2]) if result[2] else None,
                "created_at": result[3],
                "from_cache": True,
            }

        return None

    def set(self, query: str, answer: str, context: list = None) -> None:
        """
        Сохранение ответа в кеш.

        Args:
            query: текст запроса
            answer: текст ответа
            context: список документов, использованных как контекст
        """
        query_hash = self._get_query_hash(query)
        context_json = json.dumps(context) if context else None

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT OR REPLACE INTO cache (
                query_hash, query, answer, context, created_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            query_hash,
            query,
            answer,
            context_json,
            datetime.now().isoformat(),
        ))

        conn.commit()
        conn.close()

    def clear(self) -> None:
        """Очистка всего кеша."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("DELETE FROM cache")

        conn.commit()
        conn.close()

    def get_stats(self) -> Dict[str, Any]:
        """
        Получение статистики кеша.

        Returns:
            словарь со статистикой
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM cache")
        count = cursor.fetchone()[0]

        cursor.execute(
            "SELECT MIN(created_at), MAX(created_at) FROM cache"
        )
        dates = cursor.fetchone()

        conn.close()

        size_mb = 0.0
        if self.db_path.is_file():
            size_mb = self.db_path.stat().st_size / (1024 * 1024)

        return {
            "total_entries": count,
            "oldest_entry": dates[0] if dates[0] else None,
            "newest_entry": dates[1] if dates[1] else None,
            "db_size_mb": size_mb,
            "db_path": str(self.db_path),
        }
