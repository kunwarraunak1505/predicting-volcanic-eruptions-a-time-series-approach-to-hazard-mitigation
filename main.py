import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Generate synthetic data (replace with actual data loading in a real-world scenario)
data = {
    'Date': pd.to_datetime(['2023-01-01', '2023-01-08', '2023-01-15', '2023-01-22', '2023-01-29',
                           '2023-02-05', '2023-02-12', '2023-02-19', '2023-02-26', '2023-03-05']),
    'Seismic_Activity': [10, 12, 15, 14, 16, 18, 20, 19, 22, 25],
    'Gas_Emission': [50, 55, 60, 58, 65, 70, 75, 72, 80, 85]
}
df = pd.DataFrame(data)
df = df.set_index('Date')

# Data preprocessing: scaling
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df)
df_scaled = pd.DataFrame(scaled_data, columns=['Seismic_Activity', 'Gas_Emission'], index=df.index)


# ARIMA model (example - needs parameter tuning for real data)
model = ARIMA(df_scaled['Seismic_Activity'], order=(1, 1, 1)) #Example order, needs tuning
model_fit = model.fit()

# Forecasting (example -  forecast horizon needs adjustment)
forecast = model_fit.forecast(steps=3)

# Inverse transform to get predictions in original scale
forecast_original_scale = scaler.inverse_transform(np.concatenate((np.array(df_scaled['Seismic_Activity'][-1:]).reshape(-1,1), forecast.reshape(-1,1)), axis=0))[-3:]

# Print the forecast
print("Forecasted Seismic Activity (next 3 weeks):")
print(forecast_original_scale)


#Note: This is a simplified example.  Real-world applications require significantly more sophisticated data handling, feature engineering, model selection, evaluation, and potentially ensemble methods.  Error handling and more robust model selection are crucial for deployment.  This example uses a simple ARIMA model; other time series models (e.g., Prophet, LSTM) might be more appropriate depending on the data characteristics.