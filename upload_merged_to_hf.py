#!/usr/bin/env python3
"""Validate and upload merged files into the versioned merged_v3 HF layout."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

from mcts_csv_schema import validate_csv_file, write_manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, default=Path("merged_v3"))
    ap.add_argument("--repo-id", default=os.environ.get("HF_REPO_ID"))
    ap.add_argument("--kind", choices=("general", "fixed", "q1_compare"), required=True)
    ap.add_argument("--tier", type=int, required=True)
    ap.add_argument("--run-id", default=os.environ.get("RUN_ID", "unknown"))
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        ap.error("HF_TOKEN environment variable is required")
    if not args.repo_id:
        ap.error("--repo-id or HF_REPO_ID is required")
    if not 0 <= args.tier <= 4:
        ap.error("--tier must be 0..4")

    files = sorted(args.input_dir.glob("*.csv"))
    if not files:
        raise SystemExit(f"No merged CSV files found in {args.input_dir}")

    for path in files:
        validate_csv_file(path, args.kind, check_rows=True)

    manifest_path = args.input_dir / f"manifest_{args.kind}_tier_{args.tier}_run_{args.run_id}.json"
    write_manifest(manifest_path, args.kind, files, args.tier, args.run_id)

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", exist_ok=True)

    base = f"merged_v3/{args.kind}"
    for path in files:
        dest = f"{base}/{path.name}"
        print(f"Uploading {path} -> {args.repo_id}:{dest}", flush=True)
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=dest,
            repo_id=args.repo_id,
            repo_type="dataset",
            commit_message=(
                f"Add merged_v3 {args.kind} tier {args.tier}, "
                f"source run {args.run_id}: {path.name}"
            ),
        )

    meta_dest = f"merged_v3/_meta/{manifest_path.name}"
    api.upload_file(
        path_or_fileobj=str(manifest_path),
        path_in_repo=meta_dest,
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message=f"Add merged_v3 schema manifest: {manifest_path.name}",
    )
    print(
        f"Uploaded {len(files)} validated CSV(s) and manifest to "
        f"https://huggingface.co/datasets/{args.repo_id}/tree/main/merged_v3"
    )


if __name__ == "__main__":
    main()
