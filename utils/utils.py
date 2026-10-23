from pathlib import Path
import json


def load_json(json_filepath: Path):
    with open(json_filepath, 'r') as f:
        return json.load(f)