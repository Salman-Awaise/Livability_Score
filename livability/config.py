"""Feature definitions, dataset paths and model parameters."""

TRAIN_CSV = "data/train.csv"
TEST_CSV = "data/test.csv"

MODEL_PATH = "model_1.pkl"
ENCODERS_PATH = "encoders.pkl"
PREDICTIONS_CSV = "get_a_room_rfr_250.csv"

ID_COLUMN = "Property_ID"
TARGET = "Habitability_score"

FEATURES = [
    "Property_Type",
    "Property_Area",
    "Number_of_Windows",
    "Number_of_Doors",
    "Furnishing",
    "Frequency_of_Powercuts",
    "Power_Backup",
    "Water_Supply",
    "Traffic_Density_Score",
    "Crime_Rate",
    "Dust_and_Noise",
    "Air_Quality_Index",
    "Neighborhood_Review",
]

CATEGORICAL_FEATURES = [
    "Property_Type",
    "Furnishing",
    "Power_Backup",
    "Water_Supply",
    "Crime_Rate",
    "Dust_and_Noise",
]

NUMERIC_IMPUTE_FEATURES = [
    "Property_Area",
    "Traffic_Density_Score",
    "Air_Quality_Index",
    "Neighborhood_Review",
]

MOST_FREQUENT_IMPUTE_FEATURES = [
    "Number_of_Windows",
    "Number_of_Doors",
    "Frequency_of_Powercuts",
]

CORRUPTED_PROPERTY_TYPE = "#R%$G&867"
CORRUPTED_PROPERTY_TYPE_LABEL = "Ranch_Home"

RANDOM_FOREST_ESTIMATORS = 250
TEST_SIZE = 0.2
RANDOM_STATE = 42
