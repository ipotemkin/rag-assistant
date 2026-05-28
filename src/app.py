"""
Консольное приложение для взаимодействия с RAG ассистентом (ProxyAPI).
"""

import sys

from config import ENV_PATH, load_env, require_api_key
from rag_pipeline import RAGPipeline

load_env()


def print_banner() -> None:
    """Вывод приветственного баннера."""
    banner = """
╔═══════════════════════════════════════════════════╗
║         RAG Ассистент (ProxyAPI)                  ║
║  Retrieval-Augmented Generation через ProxyAPI    ║
╚═══════════════════════════════════════════════════╝
    """
    print(banner)
    print("Введите 'exit' или 'quit' для выхода")
    print("Введите 'stats' для просмотра статистики")
    print("Введите 'clear' для очистки кеша\n")


def print_response(result: dict) -> None:
    """
    Форматированный вывод ответа.

    Args:
        result: словарь с результатом запроса
    """
    print(f"\n{'─'*60}")
    print(f"📝 Вопрос: {result['query']}")
    print(f"{'─'*60}")

    if result["from_cache"]:
        print("💾 Источник: КЕШ")
        if "cached_at" in result:
            print(f"   Сохранено: {result['cached_at']}")
    else:
        model = result.get("model", "LLM")
        print(f"🌐 Источник: ProxyAPI ({model})")
        print(
            f"   Использовано документов: "
            f"{len(result.get('context_docs', []))}"
        )

    print(f"\n💬 Ответ:\n{result['answer']}")

    if not result["from_cache"] and result.get("context_docs"):
        print("\n📚 Использованный контекст:")
        for i, doc in enumerate(result["context_docs"][:2], 1):
            text = doc["text"]
            preview = text[:150] + "..." if len(text) > 150 else text
            print(f"   {i}. {preview}")

    print(f"{'─'*60}\n")


def print_stats(pipeline: RAGPipeline) -> None:
    """
    Вывод статистики системы.

    Args:
        pipeline: экземпляр RAG pipeline
    """
    stats = pipeline.get_stats()

    print(f"\n{'═'*60}")
    print("📊 СТАТИСТИКА СИСТЕМЫ")
    print(f"{'═'*60}")

    print("\n🗄️  Векторное хранилище:")
    print(f"   Коллекция: {stats['vector_store']['name']}")
    print(f"   Документов: {stats['vector_store']['count']}")
    print(f"   Директория: {stats['vector_store']['persist_directory']}")

    print("\n💾 Кеш:")
    print(f"   Файл: {stats['cache'].get('db_path', '—')}")
    print(f"   Записей: {stats['cache']['total_entries']}")
    print(f"   Размер БД: {stats['cache']['db_size_mb']:.2f} MB")
    if stats["cache"]["oldest_entry"]:
        print(f"   Первая запись: {stats['cache']['oldest_entry']}")
    if stats["cache"]["newest_entry"]:
        print(f"   Последняя запись: {stats['cache']['newest_entry']}")

    print(f"\n🤖 Модель: {stats['model']}")
    print(f"🌐 Режим: {stats['mode']}")
    print(f"{'═'*60}\n")


def main() -> None:
    """Главная функция приложения."""
    print_banner()

    try:
        require_api_key()
    except ValueError:
        print("❌ Ошибка: OPENAI_API_KEY не установлен")
        print(f"\nСоздайте файл {ENV_PATH} со строками:")
        print("  OPENAI_API_KEY=ваш-ключ-proxyapi")
        print(
            "  OPENAI_BASE_URL=https://openai.api.proxyapi.ru/v1"
        )
        sys.exit(1)

    try:
        print("🚀 Инициализация системы...\n")
        pipeline = RAGPipeline(
            collection_name="api_rag_collection",
        )
        print("\n✅ Система готова к работе!\n")

    except Exception as e:
        print(f"❌ Ошибка инициализации: {e}")
        sys.exit(1)

    while True:
        try:
            user_input = input("💭 Ваш вопрос: ").strip()

            if user_input.lower() in ["exit", "quit", "q"]:
                print("\n👋 До свидания!")
                break

            if user_input.lower() == "stats":
                print_stats(pipeline)
                continue

            if user_input.lower() == "clear":
                confirm = input(
                    "⚠️  Очистить кеш? (yes/no): "
                )
                if confirm.lower() in ["yes", "y", "да"]:
                    pipeline.cache.clear()
                    print("✅ Кеш очищен")
                continue

            if not user_input:
                print("⚠️  Пожалуйста, введите вопрос\n")
                continue

            result = pipeline.query(user_input)
            print_response(result)

        except KeyboardInterrupt:
            print("\n\n👋 Прервано пользователем. До свидания!")
            break
        except Exception as e:
            print(f"\n❌ Ошибка: {e}\n")


if __name__ == "__main__":
    main()
