"""Read project resources by absolute path, independently of the launch folder."""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / 'Data' / 'raw' / 'fake_job_postings.csv'
if not RAW_DATA_PATH.is_file():
    RAW_DATA_PATH = RAW_DATA_PATH.with_suffix('.csv.gz')


def resource_signature(path):
    """Invalidate UI caches when the resource on disk changes."""
    path = Path(path).resolve()
    stat = path.stat()
    return str(path), stat.st_mtime_ns, stat.st_size


def read_raw_dataset(path=None):
    path = Path(path) if path is not None else RAW_DATA_PATH
    frame = pd.read_csv(path)
    required = {
        'job_id', 'title', 'description', 'company_profile', 'requirements',
        'benefits', 'location', 'industry', 'employment_type', 'fraudulent',
        'has_company_logo', 'has_questions', 'required_experience',
        'required_education', 'function',
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError('Dataset is missing required columns: ' + ', '.join(missing))
    if frame.empty:
        raise ValueError('Dataset contains no job postings')
    if frame['job_id'].isna().any() or not frame['job_id'].is_unique:
        raise ValueError('Dataset job IDs must be present and unique')
    if not frame['fraudulent'].isin([0, 1]).all():
        raise ValueError('Dataset labels must be 0 or 1')
    return frame
