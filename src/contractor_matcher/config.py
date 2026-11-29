"""Constants shared by data generation, training and the app."""

from pathlib import Path

SEED = 42

SKILL_POOL = [
    "plumbing", "electrical", "carpentry", "painting", "bricklaying", "roofing",
    "plastering", "tiling", "landscaping", "hvac", "welding", "glazing", "flooring",
    "masonry", "insulation", "drywall", "cabinetry", "fencing", "decking", "pest_control",
]

LOCATION_POOL = [
    "dublin", "cork", "galway", "limerick", "waterford", "athlone", "kilkenny",
    "sligo", "wexford", "drogheda", "dundalk", "navan", "tullamore", "mullingar", "longford",
]

JOBTYPE_POOL = ["maintenance", "repair", "emergency", "installation", "inspection", "renovation"]

FEATURE_COLS = ["skill_overlap", "same_location", "jobtype_match", "is_emergency", "rating", "available"]

# Common words people type instead of the skill names used in the directory
SKILL_SYNONYMS = {
    "electric": "electrical", "electrician": "electrical", "wiring": "electrical",
    "plumber": "plumbing", "pipes": "plumbing",
    "carpenter": "carpentry", "joinery": "carpentry", "joiner": "carpentry",
    "painter": "painting", "decorating": "painting",
    "bricklayer": "bricklaying", "brickwork": "bricklaying",
    "roofer": "roofing", "plasterer": "plastering", "tiler": "tiling",
    "gardening": "landscaping", "garden": "landscaping",
    "heating": "hvac", "air conditioning": "hvac", "ventilation": "hvac",
    "welder": "welding", "windows": "glazing", "glazier": "glazing",
    "floors": "flooring", "stonework": "masonry", "stone": "masonry",
    "plasterboard": "drywall", "cabinets": "cabinetry", "kitchen fitting": "cabinetry",
    "fence": "fencing", "deck": "decking", "pest control": "pest_control", "pests": "pest_control",
}

# Where `train.py` saves the model, metrics and contractor directory
ARTIFACT_DIR = Path("artifacts")
MODEL_FILE = "acceptance_model.joblib"
METRICS_FILE = "metrics.json"
CONTRACTORS_FILE = "contractors.csv"
