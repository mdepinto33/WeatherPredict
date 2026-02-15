"""
Northeast US Weather Model Package

A machine learning weather prediction model for the Northeast United States
with support for fine-tuning with additional data.
"""

from .weather_model import (
    NortheastWeatherModel,
    create_weather_model
)

from .models.base_model import (
    ModelConfig,
    WeatherPrediction,
    TrainingMetrics
)

from .data.data_loader import (
    WeatherDataSchema,
    DataSource,
    SyntheticDataSource,
    CSVDataSource,
    DataIntegrator,
    WeatherDataProcessor,
    NORTHEAST_STATIONS
)

__version__ = "1.0.0"
__author__ = "Weather Model Team"

__all__ = [
    # Main interface
    'NortheastWeatherModel',
    'create_weather_model',
    
    # Configuration
    'ModelConfig',
    'WeatherPrediction',
    'TrainingMetrics',
    
    # Data handling
    'WeatherDataSchema',
    'DataSource',
    'SyntheticDataSource',
    'CSVDataSource',
    'DataIntegrator',
    'WeatherDataProcessor',
    'NORTHEAST_STATIONS',
]
