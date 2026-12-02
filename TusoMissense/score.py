import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from tusomissense import score

CLINICAL_FEATURES = [
    "b15", "m3b", "esmc", "phylop", "spliced", "mutctx", "e1v",
    "prosst", "contacts10", "phylop_site", "phylop_max3", "esmc6b",
]
DMS_FEATURES = [
    "site2w", "15b", "saprot", "prosst", "if1", "e1v",
    "af_sasa", "af_contacts", "helixdelta", "sheetdelta",
]
SCHEMAS = {
    "clinical": {
        "features": CLINICAL_FEATURES, "ids": ["gene", "mutant1"],
        "group": "gene", "mutation_count": None,
    },
    "dms": {
        "features": DMS_FEATURES, "ids": ["DMS_id", "mutant"],
        "group": "DMS_id", "mutation_count": "nmut",
    },
}


COLLECTIONS = {
    "clinical": {
        "rows": 20727,
        "columns": [
            "gene", "mutant1", "b15", "m3b", "esmc", "phylop", "spliced",
            "mutctx", "e1v", "prosst", "contacts10", "phylop_site",
            "phylop_max3", "esmc6b",
        ],
        "feature_columns": [
            "b15", "m3b", "esmc", "phylop", "spliced", "mutctx", "e1v",
            "prosst", "contacts10", "phylop_site", "phylop_max3", "esmc6b",
        ],
        "files": [{"name": "clinical.parquet", "rows": 20727}],
    },
    "dms": {
        "rows": 2465767,
        "columns": [
            "DMS_id", "mutant", "nmut", "site2w", "15b", "saprot", "prosst",
            "if1", "e1v", "af_sasa", "af_contacts", "helixdelta", "sheetdelta",
        ],
        "feature_columns": [
            "site2w", "15b", "saprot", "prosst", "if1", "e1v",
            "af_sasa", "af_contacts", "helixdelta", "sheetdelta",
        ],
        "files": [
            {"name": "dms-000.parquet", "rows": 400000},
            {"name": "dms-001.parquet", "rows": 400000},
            {"name": "dms-002.parquet", "rows": 400000},
            {"name": "dms-003.parquet", "rows": 400000},
            {"name": "dms-004.parquet", "rows": 400000},
            {"name": "dms-005.parquet", "rows": 400000},
            {"name": "dms-006.parquet", "rows": 65767},
        ],
    },
}


def load_features(dataset, input_path=None, data_dir=None):

    schema = SCHEMAS[dataset]
    columns = schema["ids"] + ([schema["mutation_count"]] if schema["mutation_count"] else []) + schema["features"]
    if input_path is not None:
        frame = pd.read_parquet(input_path, columns=columns)
    else:
        data_dir = Path(data_dir) if data_dir is not None else Path(__file__).resolve().parent / "data"
        entry = COLLECTIONS[dataset]
        if entry["feature_columns"] != schema["features"] or entry["columns"] != columns:
            raise ValueError("The data manifest does not match the locked feature schema")
        parts = []
        for item in entry["files"]:
            path = data_dir / item["name"]
            part = pd.read_parquet(path, columns=columns)
            if len(part) != item["rows"]:
                raise ValueError(f"Row-count mismatch: {path.name}")
            parts.append(part)
        frame = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
        if len(frame) != entry["rows"]:
            raise ValueError("The full collection has an unexpected row count")
    if frame.empty:
        raise ValueError("The input collection is empty")
    if frame[schema["ids"]].isna().any().any():
        raise ValueError("Variant identifiers and group identifiers cannot be missing")
    if frame.duplicated(schema["ids"]).any():
        raise ValueError("Variant keys must be unique within the supplied collection")
    return frame


def predict_frame(frame, dataset):
    schema = SCHEMAS[dataset]
    features = frame[schema["features"]].to_numpy(dtype=np.float64)
    counts = (pd.to_numeric(frame[schema["mutation_count"]], errors="raise").to_numpy()
              if schema["mutation_count"] else np.ones(len(frame), dtype=np.int64))
    values = score(features, frame[schema["group"]].to_numpy(), counts)
    result = frame[schema["ids"]].copy()
    result["tusomissense_score"] = values
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=SCHEMAS)
    parser.add_argument("--input", type=Path,
                        help="Optional custom prepared .parquet collection; default: bundled data")
    parser.add_argument("--output", required=True, type=Path, help="New .parquet or .csv output file")
    args = parser.parse_args(argv)
    if args.input is not None and args.input.suffix.lower() != ".parquet":
        parser.error("--input must be a prepared .parquet file")
    if args.output.suffix.lower() not in {".parquet", ".csv"}:
        parser.error("--output must end in .parquet or .csv")
    if args.output.exists():
        parser.error("Output already exists; choose a new filename")
    print("Scoring the entire reference collection; storage shards are combined before scoring.",
          file=sys.stderr)
    try:
        frame = load_features(args.dataset, args.input)
        result = predict_frame(frame, args.dataset)
    except (ValueError, TypeError, KeyError, OSError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".parquet":
        result.to_parquet(args.output, index=False, compression="zstd")
    else:
        result.to_csv(args.output, index=False, float_format="%.17g")
    print(f"Wrote {len(result):,} scores to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
