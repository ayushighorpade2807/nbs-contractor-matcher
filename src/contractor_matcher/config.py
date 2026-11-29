"""Constants shared by the dataset, the models and the app."""

from pathlib import Path

SEED = 42

SKILL_POOL = [
    "plumbing", "electrical", "carpentry", "painting", "bricklaying", "roofing",
    "plastering", "tiling", "landscaping", "hvac", "welding", "glazing", "flooring",
    "masonry", "insulation", "drywall", "cabinetry", "fencing", "decking", "pest_control",
]

# Irish towns with approximate (latitude, longitude) of the town centre
TOWNS = {
    "dublin": (53.3498, -6.2603), "cork": (51.8985, -8.4756), "galway": (53.2707, -9.0568),
    "limerick": (52.6638, -8.6267), "waterford": (52.2593, -7.1101), "athlone": (53.4239, -7.9407),
    "kilkenny": (52.6541, -7.2448), "sligo": (54.2766, -8.4761), "wexford": (52.3369, -6.4633),
    "drogheda": (53.7179, -6.3561), "dundalk": (54.0090, -6.4049), "navan": (53.6528, -6.6814),
    "tullamore": (53.2739, -7.4889), "mullingar": (53.5259, -7.3381), "longford": (53.7276, -7.7998),
}
LOCATION_POOL = list(TOWNS)

JOBTYPE_POOL = ["maintenance", "repair", "emergency", "installation", "inspection", "renovation"]

# Model inputs for one (job, contractor) pair
FEATURE_COLS = [
    "skill_overlap",       # share of the job's required skills the contractor has
    "distance_km",         # contractor base to job town
    "days_until_free",     # 0 = available now
    "jobtype_match",       # contractor handles this type of job
    "is_emergency",
    "rating",              # 2.5 - 5.0
    "years_experience",
]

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

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
CONTRACTORS_CSV = "contractors.csv"
OFFERS_CSV = "job_offers.csv"
MODELS_FILE = "models.joblib"
METRICS_FILE = "metrics.json"
