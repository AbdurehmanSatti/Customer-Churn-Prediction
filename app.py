import os
import pickle
import pandas as pd
import streamlit as st

# Load the saved model (churn_model_2y.pkl is in the same folder as app.py)
model_path = os.path.join(os.path.dirname(__file__), 'churn_model_2y.pkl')
with open(model_path, 'rb') as file:
    saved = pickle.load(file)
model = saved['model']
features = saved['features']

# Average gap used in training for customers with only one order (median gap of the data)
DEFAULT_GAP = 67.57

# Page title
st.set_page_config(page_title='Customer Churn Predictor')
st.title('Customer Churn Predictor')
st.write("Enter a customer's purchase history (before today) to estimate the chance that they will stop buying in the next 3 months.")

# Input form in two columns
col1, col2 = st.columns(2)

with col1:
    frequency = st.number_input('Total number of orders', min_value=1, value=4, step=1)
    monetary = st.number_input('Total money spent', min_value=0.0, value=1200.0, step=50.0)
    unique_products = st.number_input('Number of different products bought', min_value=1, value=40, step=1)
    recency = st.number_input('Days since the last order', min_value=0, value=60, step=1)
    customer_age = st.number_input('Days since the first order', min_value=0, value=300, step=1)

with col2:
    orders_90 = st.number_input('Orders in the last 90 days', min_value=0, value=1, step=1)
    orders_180 = st.number_input('Orders in the last 180 days', min_value=0, value=2, step=1)
    spend_90 = st.number_input('Money spent in the last 90 days', min_value=0.0, value=300.0, step=50.0)
    avg_gap = st.number_input('Average days between orders (ignored if only 1 order)', min_value=0.0, value=70.0, step=5.0)
    is_uk = st.checkbox('Customer is in the United Kingdom', value=True)

# Values the app calculates itself
avg_order_value = monetary / frequency
if frequency == 1:
    avg_gap = DEFAULT_GAP   # same rule as in training: one-order customers get the median gap
overdue_ratio = recency / (avg_gap + 1)

st.write('Average order value (calculated): {:.2f}'.format(avg_order_value))
st.write('Overdue ratio (calculated): {:.2f}'.format(overdue_ratio))

# Predict when the button is clicked
if st.button('Predict churn risk'):
    # Check that the numbers make sense together
    if recency > customer_age:
        st.error('Days since the last order cannot be larger than days since the first order.')
    elif orders_90 > orders_180 or orders_180 > frequency:
        st.error('Orders must satisfy: last 90 days <= last 180 days <= total orders.')
    elif spend_90 > monetary:
        st.error('Money spent in the last 90 days cannot be larger than total money spent.')
    else:
        customer = pd.DataFrame([{
            'Frequency': frequency,
            'Monetary': monetary,
            'UniqueProducts': unique_products,
            'Recency': recency,
            'CustomerAgeDays': customer_age,
            'AvgOrderValue': avg_order_value,
            'Orders_Last90': orders_90,
            'Orders_Last180': orders_180,
            'Spend_Last90': spend_90,
            'AvgDaysBetweenOrders': avg_gap,
            'OverdueRatio': overdue_ratio,
            'IsUK': 1 if is_uk else 0
        }])
        # Same feature order that the model was trained with
        customer = customer[features]
        probability = model.predict_proba(customer)[0][1]

        st.metric('Churn probability', '{:.1f}%'.format(probability * 100))
        st.progress(float(probability))

        if probability >= 0.5:
            st.error('High risk: this customer is likely to stop buying.')
        else:
            st.success('Low risk: this customer is likely to keep buying.')

st.caption('Model: ' + saved['name'] + ' trained on UCI Online Retail II (Dec 2009 to Dec 2011). Test accuracy about 73%.')