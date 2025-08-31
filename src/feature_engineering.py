import pandas as pd
import numpy as np
# import matplotlib.pyplot as plt

def create_advanced_features(df):
    df = df.copy()
    
    # Area features
    if 'sqft_living' in df.columns:
        if 'price' in df.columns:
            df['price_per_sqft'] = df['price'] / (df['sqft_living'] + 1)

        if 'sqft_lot' in df.columns:
            df['living_to_lot_ratio'] = df['sqft_living'] / (df['sqft_lot'] + 1) #useful to indetify how bis is really the house

    if 'bedrooms' in df.columns and 'bathrooms' in df.columns:
        df['total_rooms'] = df['bedrooms'] + df['bathrooms']
    
    # 2. Temporal features 
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        df['year_sold'] = df['date'].dt.year
        df['month_sold'] = df['date'].dt.month
        df['season'] = df['month_sold'].map({
            12: 'Winter', 1: 'Winter', 2: 'Winter',
            3: 'Spring', 4: 'Spring', 5: 'Spring', 
            6: 'Summer', 7: 'Summer', 8: 'Summer',
            9: 'Fall', 10: 'Fall', 11: 'Fall'
        })

    # 3. Localization features. Is useful to know how far is the property from the center of Seattle
    if 'lat' in df.columns and 'long' in df.columns:
        # Centro de Seattle (ajusta según tu ciudad)
        center_lat, center_long = 47.6062, -122.3321
        df['distance_to_center'] = np.sqrt(
            (df['lat'] - center_lat)**2 + (df['long'] - center_long)**2
        )

    # 4. Quality features
    if 'grade' in df.columns:
        df['is_luxury'] = (df['grade'] >= 10).astype(int)
        df['is_basic'] = (df['grade'] <= 6).astype(int)

    # 5. Condition features
    if 'condition' in df.columns:
        df['is_excellent_condition'] = (df['condition'] >= 4).astype(int)
    
    return df

# def analyze_feature_importance(model, feature_names, top_n=15):
#     """Features importance analysis and visualization"""
#     importances = model.feature_importances_
#     indices = np.argsort(importances)[::-1]
    
#     # Crear DataFrame para mejor visualización
#     importance_df = pd.DataFrame({
#         'feature': [feature_names[i] for i in indices],
#         'importance': importances[indices]
#     })
    
#     print(f"Top {top_n} Features más importantes:")
#     print("=" * 50)
#     for i in range(min(top_n, len(indices))):
#         feature = importance_df.iloc[i]['feature']
#         importance = importance_df.iloc[i]['importance']
#         print(f"{i+1:2d}. {feature:<25} {importance:.4f}")
    
#     # Visualización
#     plt.figure(figsize=(12, 8))
#     plt.bar(range(top_n), importance_df['importance'][:top_n])
#     plt.title(f'Top {top_n} Feature Importances')
#     plt.xlabel('Features')
#     plt.ylabel('Importance')
#     plt.xticks(range(top_n), importance_df['feature'][:top_n], rotation=45, ha='right')
#     plt.tight_layout()
#     plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
#     plt.close()
    
#     return importance_df