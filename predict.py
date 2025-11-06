import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# Load model
model = joblib.load('models/model.pkl')

# Example input
data = {
    'Item_Identifier': ['FDA15'],
    'Item_Weight': [9.3],
    'Item_Fat_Content': ['Low Fat'],
    'Item_Visibility': [0.016047],
    'Item_Type': ['Dairy'],
    'Item_MRP': [249.8092],
    'Outlet_Identifier': ['OUT049'],
    'Outlet_Establishment_Year': [1999],
    'Outlet_Size': ['Medium'],
    'Outlet_Location_Type': ['Tier 1'],
    'Outlet_Type': ['Supermarket Type1']
}

df = pd.DataFrame(data)

# Encode categorical columns
le = LabelEncoder()
for col in ['Item_Fat_Content','Item_Type','Outlet_Identifier','Outlet_Size','Outlet_Location_Type','Outlet_Type']:
    df[col] = le.fit_transform(df[col])

# Predict sales
prediction = model.predict(df)
print(f"💰 Predicted Sales: {prediction[0]:.2f}")
