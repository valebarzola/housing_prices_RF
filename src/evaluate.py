from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score,mean_absolute_percentage_error
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy import stats
matplotlib.use('Agg')  # Use a non-interactive backend for matplotlib

def evaluate_model(model,x_test,y_test):
    predictions = model.predict(x_test)

#Metrics for predictions
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    mape = mean_absolute_percentage_error(y_test,predictions)
    median_ae = np.median(np.abs(y_test - predictions))


    residuals = y_test - predictions
#Metrics for predictions
    print(f"Metrics For evaluation:")
    print(f"Mean Absolute Percentage Error: {mape}")
    print(f"Median Absolute Error: {median_ae}")
    print(f"Mean Absolute Error: {mae}")
    print(f"Root Mean Squared Error: {rmse}")
    print(f"R^2 Score: {r2}")

#visualizations 
    fig,axes = plt.subplots(2, 2, figsize=(15, 10))

    #predictions vs actual values
    axes[0,0].scatter(y_test, predictions, alpha=0.5)
    axes[0,0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0,0].set_xlabel('Real Prices')
    axes[0,0].set_ylabel('Predictions')
    axes[0,0].set_title('Predictions vs Real Values')

    #Residuals distribution
    axes[0,1].hist(residuals, bins=50, alpha=0.7)
    axes[0,1].set_xlabel('Residuals')
    axes[0,1].set_title('Residuals Distribution')

      # Q-Q plot

    stats.probplot(residuals, dist="norm", plot=axes[1,0])
    axes[1,0].set_title('Q-Q Plot of Residuals')

    # Residuals vs Predictions
    axes[1,1].scatter(predictions, residuals, alpha=0.6)
    axes[1,1].axhline(y=0, color='r', linestyle='--')
    axes[1,1].set_xlabel('Predictions')
    axes[1,1].set_ylabel('Residuals')
    axes[1,1].set_title('Residuals vs Predictions')

    plt.tight_layout()
    plt.savefig('model_evaluation.png')
    plt.show()
    
    return {'mae': mae, 'rmse': rmse, 'r2': r2, 'mape': mape}
    
    