import os
from dotenv import load_dotenv
from src.processing import DataProcessor

load_dotenv()


def print_author():
    print(f"Автор проекта: {os.getenv('AUTHOR')}")


def main():
    print_author()

    processor = DataProcessor()

    raw_df = processor.load_data()
    tenge_df = processor.load_currency_rates()
    df = processor.preprocessing(raw_df, tenge_df)

    print(f"\nСтрок после очистки: {len(df)}")
    print(f"Описание очищенных данных: {df.info}")

    user_profile = processor.user_profile_construction(df)
    print(f"Пользователей в выборке: {len(user_profile)}")
    print(f"Доля вернувшихся (2+ заказа): {round(user_profile['is_two'].mean(), 2)}")

    print("\n=== RETENTION ПО ТИПУ МЕРОПРИЯТИЯ ===")
    print(processor.retention(user_profile, "first_event_type").round(3))

    print("\n=== RETENTION ПО ТИПУ УСТРОЙСТВА ===")
    print(processor.retention(user_profile, "first_device_type").round(3))

    print("\n=== RETENTION ПО ТОП-10 РЕГИОНАМ ===")
    top10 = user_profile["first_region"].value_counts().head(10).index
    print(processor.retention(user_profile, "first_region").loc[top10].round(3))

    print("\n=== КОРРЕЛЯЦИЯ phi_k С СЕГМЕНТОМ ЗАКАЗОВ ===")
    print(processor.correlation_analysis(user_profile).round(3))

    print("\n=== КРАТКИЙ ВЫВОД ===")
    print("- Основной трафик: mobile, концерты, два ведущих региона.")
    print("- Доля вернувшихся стабильна (~61%) и слабо зависит от точки входа.")
    print("- Сильнее всего с числом заказов связаны даты заказов и интервал между ними.")
    print("- День недели первой покупки не влияет на возврат.")


main()
