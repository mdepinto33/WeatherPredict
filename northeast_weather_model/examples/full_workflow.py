#!/usr/bin/env python3
"""
Example: Complete Weather Model Workflow

This script demonstrates the full workflow of:
1. Creating a weather model
2. Training with synthetic data
3. Making predictions
4. Fine-tuning with new data
5. Saving and loading the model

Run from the project root:
    python examples/full_workflow.py
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parents[2]  # parent of the package dir
sys.path.insert(0, str(project_root))


from datetime import datetime, timedelta
import numpy as np
import pandas as pd

from northeast_weather_model import (
    NortheastWeatherModel,
    create_weather_model,
    SyntheticDataSource,
    CSVDataSource,
    WeatherDataSchema,
    NORTHEAST_STATIONS
)


def main():
    print("=" * 60)
    print("Northeast US Weather Model - Full Workflow Example")
    print("=" * 60)
    
    # -------------------------------------------------------------------------
    # Step 1: Create the Weather Model
    # -------------------------------------------------------------------------
    print("\n1. Creating weather model...")
    
    model = create_weather_model(
        model_name="northeast_demo_v1",
        lookback_hours=24,
        forecast_hours=24
    )
    
    print(f"   Model: {model.config.model_name}")
    print(f"   Lookback: {model.config.lookback_hours} hours")
    print(f"   Forecast: {model.config.forecast_hours} hours")
    
    # -------------------------------------------------------------------------
    # Step 2: Generate Synthetic Training Data
    # -------------------------------------------------------------------------
    print("\n2. Generating synthetic training data...")
    
    # Create synthetic data source
    data_source = SyntheticDataSource(seed=42)
    
    # Define training period (6 months of hourly data)
    train_start = datetime(2023, 1, 1)
    train_end = datetime(2023, 6, 30)
    
    # Select stations for training
    training_locations = [
        NORTHEAST_STATIONS['boston'],
        NORTHEAST_STATIONS['new_york'],
        NORTHEAST_STATIONS['philadelphia'],
        NORTHEAST_STATIONS['washington_dc'],
        NORTHEAST_STATIONS['buffalo'],
    ]
    
    print(f"   Training period: {train_start.date()} to {train_end.date()}")
    print(f"   Locations: {len(training_locations)} cities")
    
    # -------------------------------------------------------------------------
    # Step 3: Train the Model
    # -------------------------------------------------------------------------
    print("\n3. Training the model...")
    
    metrics = model.train_from_source(
        data_source=data_source,
        start_date=train_start,
        end_date=train_end,
        locations=training_locations,
        validation_split=0.2,
        verbose=True
    )
    
    print("\n   Training Results:")
    if metrics:
        m = metrics[0]
        print(f"   - Train Loss: {m.train_loss:.4f}")
        print(f"   - Val Loss: {m.val_loss:.4f}")
        print(f"   - R² Score: {m.r2_score:.4f}")
        print(f"   - Temperature MAE: {m.mae_temperature:.2f}°C")
    
    # -------------------------------------------------------------------------
    # Step 4: Make Predictions
    # -------------------------------------------------------------------------
    print("\n4. Making predictions...")
    
    # Generate test data
    test_start = datetime(2023, 7, 1)
    test_end = datetime(2023, 7, 7)
    
    test_data = data_source.fetch_data(
        test_start, 
        test_end,
        locations=[NORTHEAST_STATIONS['boston']]
    )
    
    predictions, uncertainties = model.predict(test_data, return_uncertainty=True)
    
    print(f"   Generated {len(predictions)} predictions")
    print(f"   Temperature prediction range: {predictions[:, 0].min():.1f}°C to {predictions[:, 0].max():.1f}°C")
    print(f"   Average uncertainty: ±{uncertainties[:, 0].mean():.2f}°C")
    
    # -------------------------------------------------------------------------
    # Step 5: Make a Forecast from Current Conditions
    # -------------------------------------------------------------------------
    print("\n5. Making a forecast from current conditions...")
    
    current_conditions = {
        'temperature': 22.0,
        'humidity': 65.0,
        'precipitation': 0.0,
        'wind_speed': 5.5,
        'wind_direction': 270.0,
        'pressure': 1015.0,
        'cloud_cover': 30.0
    }
    
    boston_location = (42.36, -71.06)
    
    forecast = model.forecast(
        current_conditions=current_conditions,
        location=boston_location,
        hours_ahead=24,
        return_uncertainty=True
    )
    
    print(f"   Location: Boston ({boston_location})")
    print(f"   24-hour forecast:")
    for pred in forecast:
        print(f"   - Temperature: {pred.temperature:.1f}°C (±{pred.temperature_uncertainty:.1f})")
        print(f"   - Precipitation: {pred.precipitation:.1f}mm")
        print(f"   - Humidity: {pred.humidity:.1f}%")
        print(f"   - Wind: {pred.wind_speed:.1f} m/s @ {pred.wind_direction:.0f}°")
    
    # -------------------------------------------------------------------------
    # Step 6: Fine-tune with New Data
    # -------------------------------------------------------------------------
    print("\n6. Fine-tuning with new data...")
    
    # Generate new data (simulating data from a new time period)
    fine_tune_start = datetime(2023, 7, 1)
    fine_tune_end = datetime(2023, 8, 31)
    
    # Use a different seed to simulate slightly different weather patterns
    new_data_source = SyntheticDataSource(seed=123)
    
    fine_tune_metrics = model.fine_tune_from_source(
        data_source=new_data_source,
        start_date=fine_tune_start,
        end_date=fine_tune_end,
        locations=training_locations,
        freeze_base_layers=True,
        verbose=True
    )
    
    print("\n   Fine-tuning Results:")
    if fine_tune_metrics:
        m = fine_tune_metrics[0]
        print(f"   - Train Loss: {m.train_loss:.4f}")
        print(f"   - Val Loss: {m.val_loss:.4f}")
        print(f"   - R² Score: {m.r2_score:.4f}")
    
    # -------------------------------------------------------------------------
    # Step 7: Get Feature Importance
    # -------------------------------------------------------------------------
    print("\n7. Feature importance analysis...")
    
    importance = model.get_feature_importance()
    
    # Sort by importance
    sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    
    print("   Top 10 most important features:")
    for i, (feature, score) in enumerate(sorted_importance[:10], 1):
        print(f"   {i:2d}. {feature}: {score:.4f}")
    
    # -------------------------------------------------------------------------
    # Step 8: Save and Load the Model
    # -------------------------------------------------------------------------
    print("\n8. Saving and loading the model...")
    
    save_path = Path("./saved_models/demo_model")
    model.save(save_path)
    
    # Create a new model instance and load
    loaded_model = create_weather_model()
    loaded_model.load(save_path)
    
    # Verify loaded model works
    new_predictions, _ = loaded_model.predict(test_data, return_uncertainty=True)
    
    # Check predictions match
    prediction_diff = np.abs(predictions - new_predictions).mean()
    print(f"   Prediction difference after load: {prediction_diff:.6f}")
    
    # -------------------------------------------------------------------------
    # Step 9: Training Summary
    # -------------------------------------------------------------------------
    print("\n9. Model Summary:")
    
    summary = loaded_model.get_training_summary()
    for key, value in summary.items():
        print(f"   {key}: {value}")
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
