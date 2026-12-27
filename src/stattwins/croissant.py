"""Generate MLCommons Croissant JSON-LD metadata & dataset card for KDD D&B."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def write_croissant_metadata(
    out_path: Path,
    n_core: int,
    n_variants: int,
    n_scenarios: int,
) -> Dict[str, Any]:
    doc = {
        "@context": {
            "@language": "en",
            "@vocab": "https://schema.org/",
            "cr": "http://mlcommons.org/croissant/",
            "dct": "http://purl.org/dc/terms/",
        },
        "@type": "Dataset",
        "name": "StatTwins",
        "description": (
            "A metamorphic, simulation-validated benchmark of paired statistical analysis "
            "tasks testing whether LLMs adapt analysis plans when exactly one design fact "
            "changes on a shared data-generating process, across explicit (L1), semantic-schema "
            "(L2a), and opaque-schema (L2b) information levels."
        ),
        "version": "0.1.0",
        "license": "https://opensource.org/licenses/MIT",
        "keywords": [
            "statistical reasoning",
            "LLM evaluation",
            "metamorphic testing",
            "experimental design",
            "benchmark",
        ],
        "creator": {"@type": "Person", "name": "Anonymous (Double-Blind Submission)"},
        "datePublished": "2026-12-20",
        "distribution": [
            {
                "@type": "cr:FileObject",
                "@id": "instances_core",
                "name": "instances_core.jsonl",
                "encodingFormat": "application/jsonl",
                "description": f"{n_core} core twin instances ({n_scenarios} scenarios x 2 twins x 3 levels).",
            },
            {
                "@type": "cr:FileObject",
                "@id": "instances_invariance",
                "name": "instances_invariance.jsonl",
                "encodingFormat": "application/jsonl",
                "description": f"{n_variants} invariance and decoy-phrasing variants.",
            },
        ],
        "recordSet": [
            {
                "@type": "cr:RecordSet",
                "@id": "core_records",
                "field": [
                    {"@type": "cr:Field", "name": "instance_id", "dataType": "sc:Text"},
                    {"@type": "cr:Field", "name": "scenario_id", "dataType": "sc:Text"},
                    {"@type": "cr:Field", "name": "factor", "dataType": "sc:Text"},
                    {"@type": "cr:Field", "name": "twin", "dataType": "sc:Text"},
                    {"@type": "cr:Field", "name": "level", "dataType": "sc:Text"},
                    {"@type": "cr:Field", "name": "study_description", "dataType": "sc:Text"},
                    {"@type": "cr:Field", "name": "data_diagnostics", "dataType": "sc:Text"},
                    {"@type": "cr:Field", "name": "gold", "dataType": "sc:Text"},
                ],
            }
        ],
    }
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return doc


def write_dataset_card(out_path: Path, n_core: int, n_variants: int, n_scenarios: int) -> None:
    card = {
        "name": "StatTwins",
        "version": "0.1.0",
        "license": "MIT",
        "synthetic_only": True,
        "pii_present": False,
        "n_factors": 6,
        "factors": ["pairing", "clustering", "sampling", "missingness", "assignment", "multiplicity"],
        "n_scenarios": n_scenarios,
        "n_core_instances": n_core,
        "n_invariance_variants": n_variants,
        "n_total_instances": n_core + n_variants,
        "levels": ["L1", "L2a", "L2b"],
        "variant_types": ["rename", "domain_reskin", "paraphrase", "decoy_simple"],
    }
    out_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
