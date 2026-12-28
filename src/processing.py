import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine
from phik import phik_matrix

load_dotenv()


class DataProcessor:
# Метод для подключения к базе данных и выгрузки таблицы
    def load_data(self):
        db_user = os.getenv("DB_USER")
        db_pwd = os.getenv("DB_PWD")
        db_host = os.getenv("DB_HOST")
        db_port = os.getenv("DB_PORT")
        db_name = os.getenv("DB_NAME")

        connection_string = f"postgresql+psycopg2://{db_user}:{db_pwd}@{db_host}:{db_port}/{db_name}"
        engine = create_engine(connection_string, connect_args={"sslmode": "require"})

        query = """
        SELECT p.user_id,
            p.device_type_canonical,
            p.order_id,
            p.created_dt_msk AS order_dt,
            p.created_ts_msk AS order_ts,
            p.currency_code,
            p.revenue,
            p.tickets_count,
            (p.created_dt_msk::date - LAG(p.created_dt_msk::date)
                OVER(PARTITION BY user_id ORDER BY p.created_dt_msk)) AS days_since_prev,
            p.event_id,
            e.event_name_code AS event_name,
            e.event_type_main,
            p.service_name,
            r.region_name,
            c.city_name
        FROM afisha.purchases AS p
        LEFT JOIN afisha.events AS e ON p.event_id = e.event_id
        LEFT JOIN afisha.city AS c ON e.city_id = c.city_id
        LEFT JOIN afisha.regions AS r ON c.region_id = r.region_id
        WHERE device_type_canonical IN ('mobile', 'desktop')
          AND event_type_main != 'фильм';
        """

        df = pd.read_sql_query(query, con=engine)
        return df
# Метод для загрузки датасета (информация о курсе)
    def load_currency_rates(self):
        tenge_df = pd.read_csv("data/final_tickets_tenge_df.csv")
        return tenge_df
# Метод для предобработки данных
    def preprocessing(self, df, tenge_df):

        tenge_df['data'] = pd.to_datetime(tenge_df['data'])
        df = df.merge(tenge_df[['data', 'curs']], left_on='order_dt', right_on='data', how='left')

        def to_rub(row):
            if row['currency_code'] == 'kzt':
                return row['revenue'] * row['curs'] / 100
            else:
                return row['revenue']

        df['revenue_rub'] = df.apply(to_rub, axis=1)
        df = df.drop(columns=['data', 'curs'])

        for column in ['tickets_count', 'event_id', 'order_id']:
            df[column] = pd.to_numeric(df[column], downcast='integer')
        df['days_since_prev'] = df['days_since_prev'].astype('Int16')

        for column in ['currency_code', 'event_type_main', 'service_name', 'city_name', 'region_name']:
            df[column] = df[column].str.lower().str.strip()

        biz_key = ['user_id', 'order_ts', 'order_dt', 'tickets_count', 'revenue_rub', 'service_name', 'city_name', 'device_type_canonical', 'event_id']
        df = df.drop_duplicates(subset=biz_key, keep='first')

        outliers = df['revenue_rub'].quantile(0.99)
        df = df[df['revenue_rub'] <= outliers]
        df = df[df['revenue_rub'] > 0]

        return df
# Метод для создания профиля пользователя
    def user_profile_construction(self, df):

        profile = df.sort_values(['user_id', 'order_ts'])
        user_profile = profile.groupby('user_id').agg(
            first_order=('order_ts', 'min'),
            last_order=('order_ts', 'max'),
            orders_count=('order_id', 'count'),
            avg_revenue_rub=('revenue_rub', 'mean'),
            avg_days_since_prev=('days_since_prev', 'mean'),
            first_device_type=('device_type_canonical', 'first'),
            first_region=('region_name', 'first'),
            first_event_type=('event_type_main', 'first'))

        def is_two(row):
            if row['orders_count'] >= 2:
                return 1
            else:
                return 0

        user_profile['is_two'] = user_profile.apply(is_two, axis=1)
        user_profile = user_profile[user_profile['orders_count'] <= user_profile['orders_count'].quantile(0.99)]
        user_profile['first_order'] = pd.to_datetime(user_profile['first_order'])
        user_profile['day_of_week'] = user_profile['first_order'].dt.dayofweek + 1

        return user_profile.reset_index()
# Метод для расчета удержания по сегментам
    def retention(self, user_profile, segment_col):
        return user_profile.groupby(segment_col)["is_two"].value_counts(normalize=True).unstack(fill_value=0)
# Метод для корреляционного анализа
    def correlation_analysis(self, user_profile):
        def categories(row):
            if row['orders_count'] == 1:
                return '1 заказ'
            elif row['orders_count'] == 2:
                return '2 заказа'
            elif 3 <= row['orders_count'] <= 4:
                return 'от 3 до 4 заказов'
            else:
                return 'от 5 и выше'

        user_profile['orders_segment'] = user_profile.apply(categories, axis=1)
        correlation_matrix_segment = user_profile.iloc[:, [1, 2, 4, 5, 6, 7, 8, 10, 11]].copy()

        correlation_matrix_segment['first_order'] = pd.to_datetime(correlation_matrix_segment['first_order'])
        correlation_matrix_segment['last_order'] = pd.to_datetime(correlation_matrix_segment['last_order'])

        for column in ['first_order', 'last_order']:
            correlation_matrix_segment[column] = correlation_matrix_segment[column].dt.date

        correlation_matrix_segment = correlation_matrix_segment.phik_matrix(
            interval_cols=['avg_revenue_rub', 'avg_days_since_prev', 'day_of_week'])

        correlation_matrix_segment = correlation_matrix_segment[
            correlation_matrix_segment.index != 'orders_segment'][['orders_segment']]

        return correlation_matrix_segment.sort_values(by='orders_segment', ascending=False)
