import json
import glob
import os
import pandas as pd

RAW_GLOB = "data/raw/dummyjson_products_*.json"
PROCESSED_DIR = "data/processed"
CLEAN_CSV = os.path.join(PROCESSED_DIR, "clean.csv")
JOURNAL_CSV = os.path.join(PROCESSED_DIR, "cleaning_journal.csv")


def load_raw(path_glob: str = RAW_GLOB) -> pd.DataFrame:
    """Шаг 1. Читаем последний сырой снимок и превращаем в DataFrame."""
    files = sorted(glob.glob(path_glob))
    if not files:
        raise FileNotFoundError(f"Не найдено файлов по маске {path_glob}")
    latest = files[-1]
    print(f"Читаем сырой снимок: {latest}")
    with open(latest, "r", encoding="utf-8") as f:
        data = json.load(f)
    return pd.json_normalize(data)


def normalize_types(df: pd.DataFrame) -> pd.DataFrame:
    """Шаг 2. Приводим типы: price/rating -> float, id -> int, категории -> str."""
    df = df.copy()
    df["id"] = pd.to_numeric(df["id"], errors="coerce").astype("Int64")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    for col in ["title", "category", "brand"]:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()
    # Преобразуем вложенные списки в строки, чтобы работал drop_duplicates
    for col in df.columns:
        if df[col].apply(lambda x: isinstance(x, list)).any():
            df[col] = df[col].astype(str)
    return df


def remove_duplicates(df: pd.DataFrame, journal: list) -> pd.DataFrame:
    """Шаг 3. Удаляем полные дубликаты и повторы по ключу id."""
    before = len(df)
    df = df.drop_duplicates()
    after_full = len(df)
    journal.append({
        "step": "drop_full_duplicates",
        "rows_before": before,
        "rows_after": after_full,
        "rule": "Полные дубликаты удалены",
        "reason": "Дубликаты искажают статистику",
        "could_lose": "Ничего, это точные копии"
    })

    before_key = len(df)
    df = df.drop_duplicates(subset=["id"], keep="first")
    after_key = len(df)
    journal.append({
        "step": "drop_duplicate_id",
        "rows_before": before_key,
        "rows_after": after_key,
        "rule": "Повторы бизнес-ключа id удалены (оставлен первый)",
        "reason": "id должен быть уникальным",
        "could_lose": "Возможные конфликтующие версии товара"
    })
    return df


def handle_missing(df: pd.DataFrame, journal: list) -> pd.DataFrame:
    """Шаг 4. Обрабатываем пропуски в критичных полях."""
    before = len(df)
    df = df.dropna(subset=["price", "rating"])
    after = len(df)
    journal.append({
        "step": "drop_missing_critical",
        "rows_before": before,
        "rows_after": after,
        "rule": "Удалены строки с пропуском price или rating",
        "reason": "Без цены/рейтинга нельзя ответить на исследовательский вопрос",
        "could_lose": "Товары с отсутствующей ценой/рейтингом"
    })
    return df


def fix_invalid_values(df: pd.DataFrame, journal: list) -> pd.DataFrame:
    """Шаг 5. Убираем невозможные значения: price <= 0, rating вне [0,5]."""
    before = len(df)
    mask = (df["price"] > 0) & (df["rating"] >= 0) & (df["rating"] <= 5)
    df = df[mask]
    after = len(df)
    journal.append({
        "step": "drop_invalid_values",
        "rows_before": before,
        "rows_after": after,
        "rule": "Оставлены price > 0 и 0 <= rating <= 5",
        "reason": "Цена не может быть отрицательной/нулевой, рейтинг — вне шкалы 0–5",
        "could_lose": "Товары с ошибочными данными"
    })
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Шаг 6. Добавляем производный признак: цена со скидкой."""
    df = df.copy()
    if "discountPercentage" in df.columns:
        df["price_after_discount"] = df["price"] * (1 - df["discountPercentage"] / 100)
    return df


def run_asserts(df: pd.DataFrame) -> None:
    """Шаг 7. Содержательные проверки качества."""
    assert not df.empty, "Результат не должен быть пустым"
    assert df["id"].is_unique, "id должен быть уникальным"
    assert df["price"].notna().all(), "В price не должно быть пропусков"
    assert df["rating"].notna().all(), "В rating не должно быть пропусков"
    assert (df["price"] > 0).all(), "Цена должна быть > 0"
    assert df["rating"].between(0, 5).all(), "Рейтинг должен быть в диапазоне 0–5"
    assert len(df) / 194 >= 0.9, "Доля оставшихся строк не должна упасть ниже 90%"
    print("Все assert-проверки пройдены")


def save_outputs(df: pd.DataFrame, journal: list) -> None:
    """Шаг 8. Сохраняем clean.csv и журнал очистки."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df.to_csv(CLEAN_CSV, index=False)
    pd.DataFrame(journal).to_csv(JOURNAL_CSV, index=False)
    print(f"Сохранено: {CLEAN_CSV} ({len(df)} строк)")
    print(f"Журнал: {JOURNAL_CSV}")


def main() -> None:
    journal = []
    df = load_raw()
    df = normalize_types(df)
    df = remove_duplicates(df, journal)
    df = handle_missing(df, journal)
    df = fix_invalid_values(df, journal)
    df = add_derived_features(df)
    run_asserts(df)
    save_outputs(df, journal)
    print("Очистка завершена")


if __name__ == "__main__":
    main()