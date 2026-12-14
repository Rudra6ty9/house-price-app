"""Pydantic schemas: validate incoming JSON before it ever reaches the model."""
from pydantic import BaseModel, ConfigDict, Field


class HouseFeatures(BaseModel):
    med_inc: float = Field(..., gt=0, le=20, description="Median income in block group (x $10,000)")
    house_age: float = Field(..., ge=0, le=100, description="Median house age in years")
    ave_rooms: float = Field(..., gt=0, le=200, description="Average rooms per household")
    ave_bedrms: float = Field(..., gt=0, le=50, description="Average bedrooms per household")
    population: float = Field(..., ge=0, le=50000, description="Block group population")
    ave_occup: float = Field(..., gt=0, le=1500, description="Average household members")
    latitude: float = Field(..., ge=32, le=42, description="Latitude (California)")
    longitude: float = Field(..., ge=-125, le=-114, description="Longitude (California)")

    # Default example = a Berkeley, CA block (first row of the dataset).
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "med_inc": 8.3252,
                "house_age": 41,
                "ave_rooms": 6.984,
                "ave_bedrms": 1.024,
                "population": 322,
                "ave_occup": 2.556,
                "latitude": 37.88,
                "longitude": -122.23,
            }
        }
    )


class PredictionResponse(BaseModel):
    predicted_price: float
    currency: str = "USD"
    model_name: str
