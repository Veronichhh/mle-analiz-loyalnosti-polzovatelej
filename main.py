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
    print(f"Средний чек: {round(df['revenue_rub'].mean(), 2)} руб.")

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

    print("\n=== RETENTION ПО ДНЯМ НЕДЕЛИ ===")
    weekday_return = processor.retention(user_profile, "day_of_week")
    print(weekday_return.round(3))

    print("\n=== КОРРЕЛЯЦИЯ phi_k С СЕГМЕНТОМ ЗАКАЗОВ ===")
    corr = processor.correlation_analysis(user_profile)
    print(corr.round(3))

    print("\n=== КРАТКИЙ ВЫВОД ===")
    share_returned = round(user_profile["is_two"].mean(), 2)
    mean_check = round(df["revenue_rub"].mean(), 1)
    n_users = user_profile.shape[0]
    top_name = corr.index[0]
    top_value = round(corr.iloc[0, 0], 2)
    min_day = weekday_return[1].idxmin()
    max_day = weekday_return[1].idxmax()

    print(f"- В выборке: {n_users} пользователей")
    print(f"- Средний чек: {mean_check} руб.")
    print(f"- Доля вернувшихся (2+ заказа): {share_returned}")
    print(f"- Наибольшая связь с числом заказов: {top_name} ({top_value})")
    print(
        f"- Доля возврата по дням недели: от {round(weekday_return[1].min(), 3)} "
        f"(день {min_day}) до {round(weekday_return[1].max(), 3)} (день {max_day}); "
        f"различия небольшие"
    )
    print("- Признаки точки входа (регион, устройство, тип мероприятия, день недели) слабо связаны с возвратом.")


main()
