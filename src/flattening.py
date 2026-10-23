import pandas as pd


def flatten_attribute_synsets(data):
    flattened_data = [{'attribute_name': key, 'synset': value} for key, value in data.items()]
    return pd.DataFrame(flattened_data)


def flatten_attributes(data):
    rows = []
    for entry in data:
        image_id = entry['image_id']
        for attr in entry['attributes']:
            row = {
                'image_id': image_id,
                'object_id': attr.get('object_id'),
                'synsets': attr.get('synsets'),
                'h': attr.get('h'),
                'w': attr.get('w'),
                'x': attr.get('x'),
                'y': attr.get('y'),
                'names': attr.get('names')
            }
            rows.append(row)
    return pd.DataFrame(rows)


def flatten_relationships(data):
    rows = []
    for entry in data:
        for rel in entry.get('relationships', []):
            obj = rel.get('object', {})
            subj = rel.get('subject', {})
            row = {
                'relationship_id': rel.get('relationship_id'),
                'predicate': rel.get('predicate'),
                'object_id': obj.get('object_id'),
                'object_name': obj.get('name') or (obj.get('names') or [None])[0],
                'object_synsets': obj.get('synsets'),
                'object_h': obj.get('h'),
                'object_w': obj.get('w'),
                'object_x': obj.get('x'),
                'object_y': obj.get('y'),
                'subject_id': subj.get('object_id'),
                'subject_name': subj.get('name') or (subj.get('names') or [None])[0],
                'subject_synsets': subj.get('synsets'),
                'subject_h': subj.get('h'),
                'subject_w': subj.get('w'),
                'subject_x': subj.get('x'),
                'subject_y': subj.get('y'),
                'synsets': rel.get('synsets'),
            }
            rows.append(row)
    return pd.DataFrame(rows)