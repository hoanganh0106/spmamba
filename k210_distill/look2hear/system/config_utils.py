"""Configuration helpers without audio augmentation dependencies."""
from collections.abc import MutableMapping


def flatten_dict(config, parent_key='', sep='_'):
    result = {}
    for key, value in config.items():
        name = f'{parent_key}{sep}{key}' if parent_key else key
        if isinstance(value, MutableMapping):
            result.update(flatten_dict(value, name, sep))
        else:
            result[name] = value
    return result
