"""
Flatten Visual Genome relationships.json and attributes.json into structured `.joblib` files.
"""

import joblib
import os
from src.flattening import (flatten_relationships, flatten_attributes, flatten_attribute_synsets,
                            remap_predicate_synsets)
from pathlib import Path
import logging
from utils.utils import load_json

def main():
    logger = logging.getLogger("scripts.process_flattening")
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    logger.info(f"Data directory: {data_dir}")

    # Flatten relationships.json
    rel_json = os.path.join(data_dir, "relationships.json")
    data = load_json(rel_json)

    relationships_data = flatten_relationships(data)

    # F8: fix Visual Genome's predicate synsets ("on" -> along.r.01, "riding"
    # -> depend_on.v.01, ...); originals kept in `vg_synsets`.
    # PREDICATE_REMAP=off keeps them unchanged.
    relationships_data, n_changed = remap_predicate_synsets(relationships_data)
    logger.info(f"Predicate synset remap: {n_changed:,} of {len(relationships_data):,} "
                f"relationships changed")

    logger.info("Flattened DataFrame for relationships.json:")
    logger.info(relationships_data.head())

    rel_joblib = os.path.join(data_dir, "relationships.joblib")
    joblib.dump(relationships_data, rel_joblib, compress=3)

    logger.info(f"Successfully saved flattened relationships.json to {rel_joblib}")

    # Flatten attributes.json
    attr_json = os.path.join(data_dir, "attributes.json")
    if os.path.exists(attr_json):
        attr_data = load_json(attr_json)
        attributes_data = flatten_attributes(attr_data)

        logger.info("Flattened DataFrame for attributes.json:")
        logger.info(attributes_data.head())

        attr_joblib = os.path.join(data_dir, "attributes.joblib")
        joblib.dump(attributes_data, attr_joblib, compress=3)

        logger.info(f"Successfully saved flattened attributes.json to {attr_joblib}")
    else:
        logger.warning(f"attributes.json not found at {attr_json}; skipping attribute flattening")

    # Flatten attribute_synsets.json
    attr_syn_json = os.path.join(data_dir, "attribute_synsets.json")
    if os.path.exists(attr_syn_json):
        attr_syn_data = load_json(attr_syn_json)
        attribute_synsets_data = flatten_attribute_synsets(attr_syn_data)

        logger.info("Flattened DataFrame for attribute_synsets.json:")
        logger.info(attribute_synsets_data.head())

        attr_syn_joblib = os.path.join(data_dir, "attribute_synsets.joblib")
        joblib.dump(attribute_synsets_data, attr_syn_joblib, compress=3)

        logger.info(f"Successfully saved flattened attribute_synsets.json to {attr_syn_joblib}")
    else:
        logger.warning(f"attribute_synsets.json not found at {attr_syn_json}; skipping attribute synset flattening")


if __name__ == "__main__":
    main()
