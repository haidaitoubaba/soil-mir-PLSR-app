"""Link reference records and review decisions to individual spectra in local files."""
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote

from .spectra import list_spectrum_names, source_path


def match_scan_keys(requested, available):
    """An exact source key takes precedence; a bare in-table ID must be unique."""
    available = set(available)
    by_id = defaultdict(list)
    for key in available:
        if "::" in key:
            by_id[unquote(key.split("::", 1)[1])].append(key)
    matched = {}
    for name in dict.fromkeys(requested):
        candidates = by_id.get(name, ())
        if name in available or not candidates:
            matched[name] = name
        elif len(candidates) == 1:
            matched[name] = candidates[0]
        else:
            choices = ", ".join(sorted(candidates))
            raise ValueError(f"Ambiguous scan ID {name!r}. Use its full source key: {choices}")
    sources = {}
    for name, key in matched.items():
        if key in sources:
            raise ValueError(f"{name!r} and {sources[key]!r} refer to the same scan: {key}")
        sources[key] = name
    return matched


def reference_keys(directory, names):
    directory = Path(directory).expanduser()
    if directory.is_dir() and any(p.suffix.lower() == ".csv" for p in directory.iterdir()):
        return match_scan_keys(names, list_spectrum_names(directory))
    return {name: name for name in names}


def scan_inventory(directory):
    names = list_spectrum_names(directory)
    paths = {name: source_path(directory, name) for name in names}
    stats = {path: path.stat() for path in set(paths.values())}
    return tuple((name, stats[path].st_size, stats[path].st_mtime_ns)
                 for name, path in paths.items())


def source_hashes(directory, names, digest):
    paths = {name: source_path(directory, name) for name in names}
    hashes = {path: digest(path) for path in set(paths.values())}
    return {name: hashes[path] for name, path in paths.items()}
