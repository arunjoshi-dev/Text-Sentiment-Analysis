import yaml
from pathlib import Path

def load_config():
    # project_root = TextSentimentAnalysis/
    project_root = Path(__file__).resolve().parents[1]

    # Load YAML
    config_path = project_root / "config" / "config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Convert ALL paths to ABSOLUTE
    train_path = project_root / config["paths"]["train_path"]
    val_path   = project_root / config["paths"]["val_path"]

    model_dir = project_root / config["model"]["dir"]
    model_path = model_dir / config["model"]["model_file"]
    vectorizer_path = model_dir / config["model"]["vectorizer_file"]

    config["paths"]["train_path"] = str(train_path)
    config["paths"]["val_path"]   = str(val_path)

    config["model"]["dir"] = str(model_dir)
    config["model"]["model_path"] = str(model_path)
    config["model"]["vectorizer_path"] = str(vectorizer_path)

    return config
