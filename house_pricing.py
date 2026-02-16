import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

raw_data = {
    'Area_sqm': [60, 85, 120, 150, 40, 200, 110, 95, 180, 75],
    'Bedrooms': [2, 3, 3, 4, 1, 5, 2, 3, 4, 2],
    'Price_Million': [2.5, 3.8, 4.5, 6.2, 1.8, 8.5, 4.0, 3.9, 7.5, 3.0]
}

df = pd.DataFrame(raw_data)
df.loc[2, 'Area_sqm'] = np.nan
df.loc[6, 'Area_sqm'] = np.nan

area_median = df['Area_sqm'].median()
df['Area_sqm'] = df['Area_sqm'].fillna(area_median)

area_mean = df['Area_sqm'].mean()
area_std = df['Area_sqm'].std()

bed_mean = df['Bedrooms'].mean()
bed_std = df['Bedrooms'].std()

df['Area_scaled'] = (df['Area_sqm'] - area_mean)/area_std
df['Bedrooms_scaled'] = (df['Bedrooms']- bed_mean)/bed_std

X = df[['Area_scaled','Bedrooms_scaled']].values
y = df['Price_Million'].values

ones = np.ones((X.shape[0],1))
X_b = np.concatenate([ones,X], axis=1)

weight = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y

y_predic = X_b @ weight
error = y_predic.flatten() - y
MSE = np.mean(error**2)


print(f"Area_weight: {weight[1]:.2f}")
print(f"Bedrooms_weight: {weight[2]:.2f}")
print(f"Bias: {weight[0]:.2f}")
print(f"MSE: {MSE:.2f}")
print()

new_area = 160
new_bed = 3
new_area_scaled = (new_area - area_mean)/area_std
new_bed_scaled = (new_bed - bed_mean)/bed_std

new_predict = weight[0] + (weight[1] * new_area_scaled) + (weight[2] * new_bed_scaled)
print(f"New room area: {new_area}")
print(f"New room bedroom: {new_bed}")
print(f"prediction price: {new_predict:.2f} m")

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.scatter(df['Area_sqm'], y, color='red', label='Actual data')
plt.scatter(df['Area_sqm'], y_predic, color='blue', label ='Model prediction')
plt.legend()
plt.xlabel('Area(sqm)')
plt.ylabel('Price(m)')

plt.subplot(1,2,2)
plt.scatter(df['Bedrooms'], y, color='red', label='Actual data')
plt.scatter(df['Bedrooms'], y_predic, color='blue', label='Model prediction')
plt.legend()
plt.xlabel('Bedroom amount(unit)')
plt.ylabel('Price(m)')

plt.show()