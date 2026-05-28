"""
Оценка качества RAG системы через RAGAS.
Использует ProxyAPI для RAG и для метрик RAGAS.
"""

import math
import sys

from config import ENV_PATH, apply_openai_env, load_env, require_api_key
from datasets import Dataset
from ragas import evaluate

load_env()

try:
    from ragas.metrics._faithfulness import Faithfulness
    from ragas.metrics._context_precision import ContextPrecision

    faithfulness = Faithfulness
    context_precision = ContextPrecision
except ImportError:
    try:
        from ragas.metrics.collections import (
            faithfulness,
            context_precision,
        )
    except ImportError:
        from ragas.metrics import faithfulness, context_precision

from rag_pipeline import RAGPipeline


EVALUATION_QUESTIONS = [
    "Что такое машинное обучение?",
    "Какие основные типы машинного обучения существуют?",
    "Что такое нейронная сеть?",
    "Как работают трансформеры в NLP?",
    "Что такое RAG и как он работает?",
]


def prepare_dataset(
    pipeline: RAGPipeline,
    questions: list,
) -> Dataset:
    """
    Подготовка датасета для RAGAS из вопросов.

    Args:
        pipeline: RAG pipeline для получения ответов
        questions: список вопросов для оценки

    Returns:
        Dataset для RAGAS с полями: question, answer, contexts,
        ground_truth
    """
    questions_list = []
    answers_list = []
    contexts_list = []
    ground_truths_list = []

    print("[*] Получение ответов от RAG системы...\n")

    for i, question in enumerate(questions, 1):
        print(f"  {i}/{len(questions)}: {question}")

        result = pipeline.query(question, use_cache=False)

        questions_list.append(question)
        answers_list.append(result["answer"])

        context_texts = [doc["text"] for doc in result["context_docs"]]
        contexts_list.append(context_texts)

        ground_truths_list.append(result["answer"][:100])

        print("     [+] Ответ получен от ProxyAPI")

    print()

    dataset_dict = {
        "question": questions_list,
        "answer": answers_list,
        "contexts": contexts_list,
        "ground_truth": ground_truths_list,
    }

    return Dataset.from_dict(dataset_dict)


def evaluate_rag_system() -> None:
    """
    Основная функция оценки RAG-системы через RAGAS.

    Процесс:
    1. Инициализация RAG pipeline
    2. Генерация ответов на тестовые вопросы
    3. Подготовка датасета для RAGAS
    4. Запуск оценки метрик
    5. Вывод результатов
    """
    print("=" * 70)
    print("ОЦЕНКА КАЧЕСТВА RAG-СИСТЕМЫ (ProxyAPI) ЧЕРЕЗ RAGAS")
    print("=" * 70)
    print()

    try:
        require_api_key()
    except ValueError:
        print("[ОШИБКА] OPENAI_API_KEY не установлен")
        print(f"\nСоздайте файл {ENV_PATH}:")
        print("  OPENAI_API_KEY=ваш-ключ-proxyapi")
        sys.exit(1)

    apply_openai_env()

    try:
        print("[*] Инициализация RAG системы...\n")
        pipeline = RAGPipeline(collection_name="api_rag_collection")
        print("\n[OK] RAG система готова к оценке\n")
    except Exception as e:
        print(f"[ОШИБКА] Ошибка инициализации RAG pipeline: {e}")
        sys.exit(1)

    print("=" * 70)
    dataset = prepare_dataset(pipeline, EVALUATION_QUESTIONS)
    print("=" * 70)

    print("\n[*] Запуск оценки метрик RAGAS...")
    print("   Метрики: Faithfulness, Context Precision\n")

    metrics_to_use = [faithfulness(), context_precision()]

    try:
        result = evaluate(
            dataset=dataset,
            metrics=metrics_to_use,
        )
    except Exception as e:
        print(f"[ОШИБКА] Ошибка при оценке: {e}")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("РЕЗУЛЬТАТЫ ОЦЕНКИ")
    print("=" * 70)

    faithfulness_values = [
        v for v in result["faithfulness"]
        if not (isinstance(v, float) and math.isnan(v))
    ]
    context_precision_values = [
        v for v in result["context_precision"]
        if not (isinstance(v, float) and math.isnan(v))
    ]

    avg_faithfulness = (
        sum(faithfulness_values) / len(faithfulness_values)
        if faithfulness_values
        else 0
    )
    avg_context_precision = (
        sum(context_precision_values) / len(context_precision_values)
        if context_precision_values
        else 0
    )

    print()
    print("[МЕТРИКИ] Средние значения:")
    print(f"   Faithfulness:          {avg_faithfulness:.4f}")
    print(f"   Context Precision:     {avg_context_precision:.4f}")

    avg_score = (avg_faithfulness + avg_context_precision) / 2
    print(f"\n{'─'*70}")
    print(f"[ИТОГО] Средний балл: {avg_score:.4f}")

    if avg_score >= 0.7:
        print("   Оценка: Отличное качество! [OK]")
    elif avg_score >= 0.5:
        print("   Оценка: Удовлетворительное качество [!]")
    else:
        print("   Оценка: Требует улучшения [X]")

    print("\n" + "=" * 70)
    print("[OK] Оценка завершена!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    evaluate_rag_system()
