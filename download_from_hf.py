#!/usr/bin/env python3
"""Download and validate merged_v3 CSVs from the project Hugging Face dataset."""
from __future__ import annotations

import argparse
import fnmatch
import os
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from mcts_csv_schema import validate_csv_file


def _kind_from_repo_path(repo_path: str) -> str:
    parts = Path(repo_path).parts
    if len(parts) < 3 or parts[0] != "merged_v3":
        raise ValueError(
            f"{repo_path}: data consumers may only download from merged_v3/"
        )
    kind = parts[1]
    if kind not in {"general", "fixed", "q1_compare"}:
        raise ValueError(f"{repo_path}: unsupported merged_v3 dataset kind {kind!r}")
    return kind


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-id", required=True, help="Hugging Face dataset repo id")
    ap.add_argument(
        "--pattern", required=True,
        help="repository path glob; must start with merged_v3/ (e.g. merged_v3/general/*.csv)",
    )
    ap.add_argument("--out-dir", required=True, help="local output directory (files are flattened)")
    ap.add_argument("--repo-type", default="dataset")
    ap.add_argument("--validate-rows", action="store_true",
                    help="also validate every row; upload workflow already performs full row validation")
    args = ap.parse_args()

    if not args.pattern.startswith("merged_v3/"):
        ap.error("Only merged_v3/ is allowed; merged_v2 and Git-LFS paths are retired.")
    if not args.pattern.endswith(".csv") and not args.pattern.endswith("*.csv"):
        ap.error("--pattern must select CSV files")

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    all_files = api.list_repo_files(args.repo_id, repo_type=args.repo_type)
    matched = sorted(
        f for f in all_files
        if fnmatch.fnmatch(f, args.pattern) and f.lower().endswith(".csv")
    )
    if not matched:
        raise SystemExit(
            f"No files match {args.pattern!r} in {args.repo_id} ({args.repo_type}). "
            "Run mcts-csv-merge.yml and upload the tier/kind to merged_v3 first."
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for repo_path in matched:
        kind = _kind_from_repo_path(repo_path)
        local_cache_path = hf_hub_download(
            repo_id=args.repo_id, repo_type=args.repo_type,
            filename=repo_path, token=token,
        )
        # Older merged_v3 fixed exports predate fixed_slot_policy_version.
        # The schema validator accepts only the exact known legacy header
        # when this compatibility flag is enabled; all other mismatches fail.
        validate_csv_file(
            local_cache_path,
            kind,
            check_rows=args.validate_rows,
            allow_legacy_fixed=(kind == "fixed"),
        )
        dest = out_dir / Path(repo_path).name
        if dest.exists():
            raise SystemExit(
                f"Refusing to overwrite {dest}; clear the local tier staging directory first."
            )
        shutil.copy2(local_cache_path, dest)
        print(f"Validated {repo_path} -> {dest}", flush=True)

    print(f"{len(matched)} validated merged_v3 CSV(s) downloaded -> {out_dir}")


if __name__ == "__main__":
    main()
