# RAG-ассистент

Консольный RAG-ассистент на Python: индексация документов в ChromaDB,
ответы через LLM ([ProxyAPI](https://proxyapi.ru)), кеш ответов в SQLite
и оценка качества через [RAGAS](https://docs.ragas.io/).

## Как это работает

```mermaid
flowchart LR
    Q[Вопрос пользователя] --> C{Кеш SQLite}
    C -->|есть| A[Ответ]
    C -->|нет| V[Поиск в ChromaDB]
    V --> E[Embeddings ProxyAPI]
    E --> P[Промпт + контекст]
    P --> L[Chat ProxyAPI]
    L --> S[Сохранение в кеш]
    S --> A
```

1. Запрос проверяется в кеше (`cache/api_rag_cache.db`).
2. Если ответа нет — ищутся релевантные чанки в ChromaDB.
3. Эмбеддинги и генерация идут через OpenAI-совместимый API ProxyAPI.
4. Ответ сохраняется в кеш для повторных запросов.

## Структура проекта

```
rag-assistant/
├── data/
│   └── docs.txt          # исходные документы для индексации
├── db/                   # векторное хранилище (в .gitignore)
│   └── chroma_db/        # ChromaDB
├── cache/                # кеш ответов (в .gitignore)
│   └── api_rag_cache.db  # SQLite
├── src/
│   ├── config.py         # .env, пути, клиент ProxyAPI
│   ├── vector_store.py   # chunking, embeddings, поиск
│   ├── rag_cache.py      # кеш вопрос–ответ
│   ├── rag_pipeline.py   # полный RAG-поток
│   ├── app.py            # интерактивный ассистент
│   └── evaluate_ragas.py # оценка метрик RAGAS
├── .env.example
├── requirements.txt
└── README.md
```

## Требования

- Python 3.11+
- Ключ [ProxyAPI](https://proxyapi.ru) (раздел «Ключи API»)
- Доступ в интернет для запросов к API

## Установка

```bash
cd rag-assistant
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Для оценки через RAGAS (отдельный набор зависимостей):

```bash
pip install -r requirements-eval.txt
```

Только ассистент без RAGAS (легче и быстрее):

```bash
pip install openai chromadb python-dotenv
```

## Настройка

Скопируйте пример и укажите ключ:

```bash
cp .env.example .env
```

Минимальный `.env`:

```env
OPENAI_API_KEY=ваш-ключ-proxyapi
OPENAI_BASE_URL=https://openai.api.proxyapi.ru/v1
OPENAI_CHAT_MODEL=openai/gpt-4o-mini
OPENAI_EMBEDDING_MODEL=openai/text-embedding-3-small
```

| Переменная | Назначение |
|------------|------------|
| `OPENAI_API_KEY` | Ключ ProxyAPI |
| `OPENAI_BASE_URL` | Базовый URL API (совместимый или нативный) |
| `OPENAI_CHAT_MODEL` | Модель для ответов |
| `OPENAI_EMBEDDING_MODEL` | Модель для эмбеддингов |

Нативный OpenAI API ProxyAPI (без префикса `openai/` в именах моделей) —
см. закомментированные строки в `.env.example`.

Все команды ниже выполняйте из каталога **`src/`**:

```bash
cd src
```

---

## Сценарии использования

### 1. Подготовка документов

Отредактируйте или замените файл `data/docs.txt` — это единый текст,
который будет разбит на чанки (~500 символов с перекрытием 100).

После изменения документов нужно **пересоздать индекс** (см. раздел
«Переиндексация»).

### 2. Создание эмбеддингов и индекса в ChromaDB

Индексация вызывается автоматически при первом запуске pipeline или
вручную через модуль векторного хранилища.

**Автоматически** (коллекция пуста → загрузка `data/docs.txt`):

```bash
python rag_pipeline.py
```

**Вручную** — только индексация и тестовый поиск:

```bash
python vector_store.py
```

Что происходит:

- текст режется на чанки (`_chunk_text`);
- для каждого чанка запрашивается embedding через ProxyAPI;
- векторы сохраняются в `db/chroma_db/`.

Повторный запуск при непустой коллекции **не** перезаписывает данные
(см. сообщение «Документы уже загружены»).

### 3. Интерактивный ассистент

Основной режим — диалог в терминале:

```bash
python app.py
```

Команды в сессии:

| Ввод | Действие |
|------|----------|
| любой текст | вопрос к ассистенту |
| `stats` | статистика ChromaDB и кеша |
| `clear` | очистка SQLite-кеша (с подтверждением) |
| `exit`, `quit`, `q` | выход |

При первом запуске `app.py` создаёт коллекцию `api_rag_collection`,
при необходимости индексирует документы и использует кеш
`cache/api_rag_cache.db`.

### 4. RAG pipeline из кода

```python
from rag_pipeline import RAGPipeline

pipeline = RAGPipeline(
    collection_name="api_rag_collection",
    # cache_db_path="...",   # по умолчанию cache/api_rag_cache.db
    # data_file="...",       # по умолчанию data/docs.txt
    # model="openai/gpt-4o-mini",
)

result = pipeline.query("Что такое RAG?")
print(result["answer"])
print("Из кеша:", result["from_cache"])

# без кеша (всегда свежий ответ)
result = pipeline.query("Что такое RAG?", use_cache=False)

stats = pipeline.get_stats()
```

### 5. Только векторный поиск (без LLM)

```python
from vector_store import VectorStore

store = VectorStore(collection_name="api_rag_collection")
docs = store.search("машинное обучение", top_k=3)
for doc in docs:
    print(doc["text"][:200], doc["distance"])
```

### 6. Работа с кешем ответов

```python
from rag_cache import RAGCache
from config import DEFAULT_CACHE_DB

cache = RAGCache(db_path=DEFAULT_CACHE_DB)
cache.set("вопрос", "ответ", context=["фрагмент 1"])
hit = cache.get("вопрос")
cache.clear()
print(cache.get_stats())
```

Тест модуля:

```bash
python rag_cache.py
```

### 7. Оценка качества через RAGAS

Установите зависимости для оценки:

```bash
pip install -r requirements-eval.txt
cd src
python evaluate_ragas.py
```

Скрипт:

1. инициализирует `RAGPipeline` с коллекцией `api_rag_collection`;
2. для каждого тестового вопроса получает ответ **без кеша**;
3. считает метрики **Faithfulness** и **Context Precision**;
4. выводит средние баллы и детали по вопросам.

Оценка занимает несколько минут: RAGAS дополнительно обращается к LLM.
Нужен рабочий `OPENAI_API_KEY` и баланс на ProxyAPI.

Список вопросов задаётся в `EVALUATION_QUESTIONS` в `evaluate_ragas.py`.

### 8. Переиндексация после смены документов

ChromaDB не обновляет индекс сама. Чтобы пересчитать эмбеддинги:

```bash
rm -rf ../db/chroma_db
python app.py
# или: python vector_store.py
```

Если индекс остался в старом пути `cache/chroma_db/`, перенесите каталог
в `db/chroma_db/` или удалите и проиндексируйте заново.

Кеш ответов (`api_rag_cache.db`) при этом можно оставить или очистить
командой `clear` в `app.py`.

### 9. Отдельные модули для отладки

| Команда | Назначение |
|---------|------------|
| `python config.py` | — (нет `__main__`, только импорт) |
| `python vector_store.py` | индексация + тестовый поиск |
| `python rag_cache.py` | тест SQLite-кеша |
| `python rag_pipeline.py` | несколько тестовых запросов + кеш |
| `python app.py` | интерактивный режим |
| `python evaluate_ragas.py` | метрики RAGAS |

---

## Где что хранится

| Данные | Путь |
|--------|------|
| Исходные документы | `data/docs.txt` |
| Векторный индекс | `db/chroma_db/` |
| Кеш ответов | `cache/api_rag_cache.db` |
| Секреты | `.env` (не коммитить) |

Каталоги `db/` и `cache/` в репозиторий не попадают (см. `.gitignore`).

## Устранение неполадок

**`OPENAI_API_KEY не установлен`**  
Проверьте файл `.env` в корне проекта (не в `src/`).

**`Файл data/docs.txt не найден`**  
Запускайте скрипты из `src/` или задайте абсолютный путь в `data_file`.

**Пустые или странные ответы**  
Убедитесь, что коллекция не пуста (`stats` в `app.py`), документы
релевантны вопросу, на ProxyAPI достаточно средств.

**`No module named 'langchain_community.chat_models.vertexai'`**  
Установите стек из `requirements-eval.txt`, а не только `ragas` последней
версии: в `langchain-community>=0.4` модуль Vertex AI перенесён, а RAGAS
пока импортирует старый путь.

**Ошибки RAGAS**  
Проверьте `.env` и баланс ProxyAPI; оценка требует больше времени, чем диалог.

## Ссылки

- [ProxyAPI — документация](https://proxyapi.ru/docs/overview)
- [OpenAI-совместимый API ProxyAPI](https://proxyapi.ru/docs/openai-compatible-api)
- [RAGAS](https://docs.ragas.io/)
