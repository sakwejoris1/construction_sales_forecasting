import streamlit as st
import pandas as pd
import pickle
from prophet import Prophet

st.title("Construction Sales Forecasting")

df = pd.read_csv("data/raw/sales_data.csv")
df['date'] = pd.to_datetime(df['date'])

monthly_sales = df.groupby('date')['revenue'].sum().reset_index()
monthly_sales.columns = ['ds', 'y']

model = Prophet()
model.fit(monthly_sales)

periods = st.slider("Months to forecast", 1, 24, 12)

future = model.make_future_dataframe(periods=periods, freq='M')
forecast = model.predict(future)

st.subheader("Forecast Data")
st.write(forecast[['ds', 'yhat']].tail())

st.subheader("Forecast Plot")
st.pyplot(model.plot(forecast))

st.set_page_config(
    page_title="Construction Sales Forecast",
    layout="wide"
)

st.title("📊 Construction Sales Forecasting Dashboard")
st.markdown("""
This application forecasts construction material sales using historical data
and Facebook Prophet.
""")

