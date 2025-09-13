import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, log_loss
from advanced_bayesian_forecaster_py import AdvancedBayesianForecaster # Assuming your class is saved in this file

def run_backtest_and_evaluate(model_config, backtest_period_days=252):
    """
    Runs a walk-forward backtest for a given model configuration and evaluates its performance.

    Args:
        model_config (dict): A dictionary defining the model's parameters.
        backtest_period_days (int): The number of days to run the backtest for.

    Returns:
        dict: A dictionary containing the performance metrics.
    """
    print(f"\n--- Running Backtest for Model: {model_config['name']} ---")
    
    # Instantiate the forecaster with the specified configuration
    forecaster = AdvancedBayesianForecaster(
        target_ticker=model_config['target'],
        predictor_ticker=model_config['predictor'],
        intermarket_ticker=model_config.get('intermarket'), # Use .get for optional keys
        training_period=model_config['training_period']
    )
    # Manually set the predictors for this specific test
    forecaster.predictors = model_config['predictors']
    
    # Fetch enough data for the backtest plus the initial training period
    try:
        years = int(forecaster.training_period.replace('y', ''))
        required_training_days = years * 365
    except (ValueError, AttributeError):
        print("Invalid training_period format.")
        return None

    total_days_needed = required_training_days + backtest_period_days + 150 # Buffer for TA calcs
    
    all_tickers = [forecaster.target_ticker, forecaster.predictor_ticker, '^VIX']
    if forecaster.intermarket_ticker:
        all_tickers.append(forecaster.intermarket_ticker)

    price_data = yf.download(list(set(all_tickers)), period=f"{total_days_needed}d", progress=False)['Adj Close']
    volume_data = yf.download(list(set(all_tickers) - {'^TNX', '^VIX'}), period=f"{total_days_needed}d", progress=False)['Volume']

    # --- Walk-Forward Backtest Loop ---
    predictions = []
    actuals = []
    probabilities = []

    test_data_full = price_data.iloc[-backtest_period_days:]

    for i in range(len(test_data_full)):
        current_date = test_data_full.index[i]
        print(f"Backtesting Day {i+1}/{backtest_period_days}: {current_date.date()}", end="\r")

        # Define the training data as all data up to the day before the current day
        end_train_date = current_date - pd.DateOffset(days=1)
        start_train_date = end_train_date - pd.DateOffset(days=required_training_days)
        
        train_prices = price_data.loc[start_train_date:end_train_date]
        train_volumes = volume_data.loc[start_train_date:end_train_date]
        
        # We need a bit more history for the forecast day's TA calcs
        forecast_prices = price_data.loc[:current_date].tail(150)
        forecast_volumes = volume_data.loc[:current_date].tail(150)
        
        # Train the model on the historical window
        forecaster.train(custom_price_data=train_prices, custom_volume_data=train_volumes)
        
        # Make a forecast for the current day
        posterior_up = forecaster.forecast(custom_price_data=forecast_prices, custom_volume_data=forecast_volumes)

        if posterior_up is not None:
            predictions.append(1 if posterior_up > 0.5 else 0)
            actuals.append(1 if test_data_full[forecaster.target_ticker].pct_change().loc[current_date] > 0 else 0)
            probabilities.append(posterior_up)

    print("\nBacktest complete.")
    
    # --- Calculate Performance Metrics ---
    if not actuals:
        return {"error": "No valid predictions were made."}

    accuracy = accuracy_score(actuals, predictions)
    precision = precision_score(actuals, predictions, zero_division=0)
    
    # For log loss, we need probabilities for both classes [P(down), P(up)]
    prob_matrix = np.array([[1-p, p] for p in probabilities])
    logloss = log_loss(actuals, prob_matrix)

    return {
        "Accuracy": accuracy,
        "Precision (for 'Up' days)": precision,
        "Log Loss": logloss
    }


if __name__ == "__main__":
    # --- Define Model Configurations ---
    
    # Configuration for the simpler, previous model
    simple_model_config = {
        "name": "Simple Model (Market Data Only)",
        "target": "GOOGL",
        "predictor": "^GSPC",
        "intermarket": None,
        "training_period": "2y",
        "predictors": ['predictor_return', 'predictor_rel_vol'] 
    }
    
    # Configuration for your new, advanced model
    advanced_model_config = {
        "name": "Advanced Model (Market + Hurst + Intermarket)",
        "target": "GOOGL",
        "predictor": "^GSPC",
        "intermarket": "^TNX",
        "training_period": "2y",
        "predictors": ['predictor_return', 'predictor_rel_vol', 'hurst_exponent', 'intermarket_yield_change']
    }

    # --- Run Evaluations ---
    simple_model_results = run_backtest_and_evaluate(simple_model_config)
    advanced_model_results = run_backtest_and_evaluate(advanced_model_config)

    # --- Print Comparative Summary ---
    print("\n" + "="*50)
    print("--- Model Performance Comparison ---")
    print("="*50)
    
    results_df = pd.DataFrame([simple_model_results, advanced_model_results], index=['Simple Model', 'Advanced Model'])
    
    pd.options.display.float_format = '{:,.3f}'.format
    print(results_df)

    print("\n--- Interpretation ---")
    print("Accuracy: Higher is better. What percentage of days was the direction correct?")
    print("Precision: Higher is better. When the model predicted 'Up', how often was it right?")
    print("Log Loss: Lower is better. Measures the accuracy of the probability forecast, penalizing confident wrong bets.")

