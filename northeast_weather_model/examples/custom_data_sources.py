#!/usr/bin/env python3
"""
Example: Integrating Custom Data Sources

This script demonstrates how to:
1. Create custom data sources for your own data
2. Define custom schemas for different data formats
3. Integrate data from multiple sources
4. Fine-tune models with data from new sources

This is the key functionality for seamlessly adding new data to the model.
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from datetime import datetime
import numpy as np
import pandas as pd
from abc import ABC

from northeast_weather_model import (
    NortheastWeatherModel,
    create_weather_model,
    DataSource,
    WeatherDataSchema,
    SyntheticDataSource,
    DataIntegrator,
    NORTHEAST_STATIONS
)


# =============================================================================
# EXAMPLE 1: Custom Data Source for NOAA-style Data
# =============================================================================

class NOAADataSource(DataSource):
    """
    Example custom data source for NOAA-formatted weather data.
    
    NOAA data typically uses different column names and units.
    This class handles the conversion to our standard schema.
    """
    
    def __init__(self, data_directory: str):
        self.data_dir = Path(data_directory)
        
        # NOAA-specific schema
        self.schema = WeatherDataSchema(
            timestamp_col='DATE',
            latitude_col='LATITUDE',
            longitude_col='LONGITUDE',
            temperature_col='TAVG',  # Average temperature
            precipitation_col='PRCP',  # Precipitation
            humidity_col='RHAV',  # Relative humidity average
            wind_speed_col='AWND',  # Average wind speed
            wind_direction_col='WDF2',  # Wind direction
            pressure_col='SLP',  # Sea level pressure
            cloud_cover_col='ACSH'  # Cloud cover
        )
    
    def get_schema(self) -> WeatherDataSchema:
        return self.schema
    
    def fetch_data(
        self,
        start_date: datetime,
        end_date: datetime,
        locations=None
    ) -> pd.DataFrame:
        """
        Fetch and convert NOAA data to standard format.
        
        In a real implementation, this would read from NOAA files
        or API. Here we simulate the data.
        """
        # Simulate NOAA-style data
        records = []
        
        stations = locations or [
            {'lat': 42.36, 'lon': -71.06, 'station': 'KBOS'},
            {'lat': 40.71, 'lon': -74.01, 'station': 'KJFK'},
        ]
        
        current = start_date
        while current <= end_date:
            for station in stations:
                # NOAA uses different units and column names
                record = {
                    'DATE': current.strftime('%Y-%m-%d %H:%M'),
                    'LATITUDE': station['lat'],
                    'LONGITUDE': station['lon'],
                    'STATION': station.get('station', 'UNKNOWN'),
                    'TAVG': np.random.normal(15, 10),  # Celsius
                    'PRCP': max(0, np.random.exponential(2)),  # mm
                    'RHAV': np.random.uniform(40, 90),  # %
                    'AWND': np.random.uniform(2, 15),  # m/s
                    'WDF2': np.random.uniform(0, 360),  # degrees
                    'SLP': np.random.normal(1013, 10),  # hPa
                    'ACSH': np.random.uniform(0, 100),  # %
                }
                records.append(record)
            
            current += pd.Timedelta(hours=1)
        
        df = pd.DataFrame(records)
        
        # Convert to standard schema column names
        column_mapping = {
            'DATE': 'timestamp',
            'LATITUDE': 'latitude',
            'LONGITUDE': 'longitude',
            'TAVG': 'temperature',
            'PRCP': 'precipitation',
            'RHAV': 'humidity',
            'AWND': 'wind_speed',
            'WDF2': 'wind_direction',
            'SLP': 'pressure',
            'ACSH': 'cloud_cover'
        }
        
        df = df.rename(columns=column_mapping)
        return df


# =============================================================================
# EXAMPLE 2: Custom Data Source for Weather Underground Format
# =============================================================================

class WeatherUndergroundSource(DataSource):
    """
    Example data source for Weather Underground personal weather station data.
    
    PWS data often has different variable names and may include
    additional sensors like UV, soil temperature, etc.
    """
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key
        
        # Weather Underground schema
        self.schema = WeatherDataSchema(
            timestamp_col='obsTimeLocal',
            latitude_col='lat',
            longitude_col='lon',
            temperature_col='tempAvg',
            precipitation_col='precipTotal',
            humidity_col='humidityAvg',
            wind_speed_col='windspeedAvg',
            wind_direction_col='winddirAvg',
            pressure_col='pressureAvg',
            cloud_cover_col='uvHigh'  # Using UV as proxy (not ideal)
        )
    
    def get_schema(self) -> WeatherDataSchema:
        return self.schema
    
    def fetch_data(self, start_date, end_date, locations=None):
        """Fetch data from Weather Underground API (simulated)."""
        
        records = []
        stations = locations or [
            {'lat': 42.35, 'lon': -71.08, 'stationId': 'KMABOSTON123'},
        ]
        
        current = start_date
        while current <= end_date:
            for station in stations:
                record = {
                    'obsTimeLocal': current.isoformat(),
                    'lat': station['lat'],
                    'lon': station['lon'],
                    'stationId': station.get('stationId'),
                    'tempAvg': np.random.normal(18, 8),
                    'precipTotal': max(0, np.random.exponential(1)),
                    'humidityAvg': np.random.uniform(35, 85),
                    'windspeedAvg': np.random.uniform(1, 12),
                    'winddirAvg': np.random.uniform(0, 360),
                    'pressureAvg': np.random.normal(1015, 8),
                    'uvHigh': np.random.uniform(0, 11),
                }
                records.append(record)
            current += pd.Timedelta(hours=1)
        
        df = pd.DataFrame(records)
        
        # Map to standard names
        column_mapping = {
            'obsTimeLocal': 'timestamp',
            'lat': 'latitude',
            'lon': 'longitude',
            'tempAvg': 'temperature',
            'precipTotal': 'precipitation',
            'humidityAvg': 'humidity',
            'windspeedAvg': 'wind_speed',
            'winddirAvg': 'wind_direction',
            'pressureAvg': 'pressure',
            'uvHigh': 'cloud_cover'  # Mapping UV to cloud cover as placeholder
        }
        
        df = df.rename(columns=column_mapping)
        return df


# =============================================================================
# EXAMPLE 3: Using the Data Integrator for Multiple Sources
# =============================================================================

def demonstrate_data_integration():
    """Show how to integrate data from multiple sources."""
    
    print("=" * 60)
    print("Data Integration Example")
    print("=" * 60)
    
    # Create standard schema
    standard_schema = WeatherDataSchema()
    integrator = DataIntegrator(standard_schema)
    
    # Get data from our synthetic source (baseline)
    print("\n1. Loading baseline synthetic data...")
    synthetic_source = SyntheticDataSource(seed=42)
    baseline_data = synthetic_source.fetch_data(
        start_date=datetime(2023, 1, 1),
        end_date=datetime(2023, 3, 31),
        locations=[NORTHEAST_STATIONS['boston']]
    )
    print(f"   Baseline records: {len(baseline_data)}")
    
    # Get data from NOAA source
    print("\n2. Loading NOAA data...")
    noaa_source = NOAADataSource(data_directory="./data/noaa")
    noaa_data = noaa_source.fetch_data(
        start_date=datetime(2023, 4, 1),
        end_date=datetime(2023, 6, 30),
        locations=[{'lat': 42.36, 'lon': -71.06, 'station': 'KBOS'}]
    )
    print(f"   NOAA records: {len(noaa_data)}")
    
    # Integrate NOAA data with baseline
    print("\n3. Integrating datasets...")
    combined_data = integrator.integrate(
        existing_data=baseline_data,
        new_data=noaa_data,
        dedup_method='keep_new'
    )
    print(f"   Combined records: {len(combined_data)}")
    
    # Get data from Weather Underground
    print("\n4. Loading Weather Underground data...")
    wu_source = WeatherUndergroundSource()
    wu_data = wu_source.fetch_data(
        start_date=datetime(2023, 7, 1),
        end_date=datetime(2023, 9, 30),
        locations=[{'lat': 42.35, 'lon': -71.08, 'stationId': 'KMABOSTON123'}]
    )
    print(f"   Weather Underground records: {len(wu_data)}")
    
    # Add Weather Underground data
    print("\n5. Integrating Weather Underground data...")
    final_data = integrator.integrate(
        existing_data=combined_data,
        new_data=wu_data,
        dedup_method='keep_new'
    )
    print(f"   Final combined records: {len(final_data)}")
    
    # Show integration log
    print("\n6. Integration Summary:")
    log_df = integrator.get_integration_summary()
    print(log_df.to_string())
    
    return final_data


# =============================================================================
# EXAMPLE 4: Fine-tuning with Custom Data
# =============================================================================

def demonstrate_fine_tuning_with_custom_data():
    """Show how to fine-tune a model with data from custom sources."""
    
    print("\n" + "=" * 60)
    print("Fine-tuning with Custom Data Sources")
    print("=" * 60)
    
    # Create and train initial model
    print("\n1. Creating and training initial model...")
    model = create_weather_model(model_name="multi_source_model")
    
    synthetic_source = SyntheticDataSource(seed=42)
    model.train_from_source(
        data_source=synthetic_source,
        start_date=datetime(2023, 1, 1),
        end_date=datetime(2023, 6, 30),
        locations=[
            NORTHEAST_STATIONS['boston'],
            NORTHEAST_STATIONS['new_york']
        ],
        verbose=True
    )
    
    # Fine-tune with NOAA data
    print("\n2. Fine-tuning with NOAA data...")
    noaa_source = NOAADataSource("./data/noaa")
    noaa_data = noaa_source.fetch_data(
        start_date=datetime(2023, 7, 1),
        end_date=datetime(2023, 8, 31),
        locations=[{'lat': 42.36, 'lon': -71.06}]
    )
    
    # Fine-tune (data is already in standard format after fetch)
    metrics = model.fine_tune(
        new_data=noaa_data,
        freeze_base_layers=True,
        verbose=True
    )
    
    print("\n   Fine-tuning results:")
    if metrics:
        print(f"   R² Score: {metrics[0].r2_score:.4f}")
    
    # Fine-tune again with Weather Underground data
    print("\n3. Fine-tuning with Weather Underground data...")
    wu_source = WeatherUndergroundSource()
    wu_data = wu_source.fetch_data(
        start_date=datetime(2023, 9, 1),
        end_date=datetime(2023, 10, 31),
        locations=[{'lat': 42.35, 'lon': -71.08}]
    )
    
    metrics = model.fine_tune(
        new_data=wu_data,
        freeze_base_layers=True,
        verbose=True
    )
    
    print("\n   Fine-tuning results:")
    if metrics:
        print(f"   R² Score: {metrics[0].r2_score:.4f}")
    
    # Show final model summary
    print("\n4. Final Model Summary:")
    summary = model.get_training_summary()
    for key, value in summary.items():
        print(f"   {key}: {value}")
    
    return model


# =============================================================================
# EXAMPLE 5: Creating a Completely Custom Data Source
# =============================================================================

class CustomSensorSource(DataSource):
    """
    Template for creating your own data source.
    
    Copy this class and modify for your specific data format.
    """
    
    def __init__(self, connection_string: str = None):
        """
        Initialize with whatever parameters you need.
        
        Args:
            connection_string: Database connection, API endpoint, file path, etc.
        """
        self.connection = connection_string
        
        # Define how your data maps to the standard schema
        # Modify these column names to match YOUR data
        self.schema = WeatherDataSchema(
            timestamp_col='your_timestamp_column',
            latitude_col='your_lat_column',
            longitude_col='your_lon_column',
            temperature_col='your_temp_column',
            precipitation_col='your_precip_column',
            humidity_col='your_humidity_column',
            wind_speed_col='your_wind_speed_column',
            wind_direction_col='your_wind_dir_column',
            pressure_col='your_pressure_column',
            cloud_cover_col='your_cloud_column'
        )
    
    def get_schema(self) -> WeatherDataSchema:
        return self.schema
    
    def fetch_data(self, start_date, end_date, locations=None):
        """
        Implement your data fetching logic here.
        
        This method should:
        1. Connect to your data source
        2. Query/read data for the given date range and locations
        3. Convert to a pandas DataFrame
        4. Rename columns to standard names
        5. Return the DataFrame
        """
        
        # YOUR CODE HERE
        # Example:
        # df = pd.read_sql(query, self.connection)
        # df = pd.read_csv(self.file_path)
        # df = requests.get(self.api_url).json()
        
        # Convert column names to standard schema
        column_mapping = {
            'your_timestamp_column': 'timestamp',
            'your_lat_column': 'latitude',
            'your_lon_column': 'longitude',
            'your_temp_column': 'temperature',
            # ... etc
        }
        
        # df = df.rename(columns=column_mapping)
        # return df
        
        raise NotImplementedError("Implement your data fetching logic!")


def main():
    """Run all examples."""
    
    # Example 1 & 2: Custom data sources are defined above
    
    # Example 3: Data integration
    combined_data = demonstrate_data_integration()
    
    # Example 4: Fine-tuning with custom data
    model = demonstrate_fine_tuning_with_custom_data()
    
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)
    print("\nKey takeaways:")
    print("1. Create custom DataSource classes for different data formats")
    print("2. Use WeatherDataSchema to map column names")
    print("3. Use DataIntegrator to combine data from multiple sources")
    print("4. Fine-tune models seamlessly with model.fine_tune()")


if __name__ == "__main__":
    main()
