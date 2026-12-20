import streamlit as st
import pandas as pd

st.title('Сравнение прогнозов цены')

baseline_file = st.file_uploader('Базовая выборка', type=['csv'])
current_file = st.file_uploader('Новая выборка', type=['csv'])

if baseline_file is None or current_file is None:
    st.info('Загрузи оба CSV с прогнозами')
    st.stop()

baseline = pd.read_csv(baseline_file)
current = pd.read_csv(current_file)


if 'prediction' not in baseline.columns or 'prediction' not in current.columns:
    st.error('В обоих CSV должна быть колонка prediction')
    st.stop()

baseline_prices = baseline['prediction']
current_prices = current['prediction']

st.subheader('Сводка по прогнозам')

left, right = st.columns(2)

with left:
    st.write('Базовая выборка')
    st.metric('Число прогнозов', len(baseline_prices))
    st.metric('Средняя цена', f'{baseline_prices.mean():.2f}')
    st.metric('Медиана', f'{baseline_prices.median():.2f}')

with right:
    st.write('Новая выборка')
    st.metric('Число прогнозов', len(current_prices))
    st.metric('Средняя цена', f'{current_prices.mean():.2f}')
    st.metric('Медиана', f'{current_prices.median():.2f}')

st.subheader('Доля прогнозов по диапазонам цен')

bins = [-float('inf'), 100, 200, 300, 400, 600, 1000, float('inf')]
labels = [
    '1. До 100',
    '2. 100–200',
    '3. 200–300',
    '4. 300–400',
    '5. 400–600',
    '6. 600–1000',
    '7. 1000 и выше',
]

baseline_bands = pd.cut(baseline_prices, bins, labels=labels, right=False)
current_bands = pd.cut(current_prices, bins, labels=labels, right=False)

distribution = pd.DataFrame({
    'Базовая': baseline_bands.value_counts(normalize=True) * 100,
    'Новая': current_bands.value_counts(normalize=True) * 100,
}).reindex(labels)

st.caption('Доля прогнозов в %. Номера на подписях задают порядок диапазонов.')
st.bar_chart(distribution, horizontal=True, stack=False)

st.subheader('Доля прогнозов не дороже указанной цены')
st.caption('По горизонтали - цена, а по вертикали процент прогнозов не выше этой цены')

thresholds = range(0, 1001, 25)
cumulative = pd.DataFrame({
    'Порог цены': thresholds,
    'Базовая': [(baseline_prices <= price).mean() * 100 for price in thresholds],
    'Новая': [(current_prices <= price).mean() * 100 for price in thresholds],
})

st.line_chart(cumulative, x='Порог цены', y_label='Доля прогнозов в %')