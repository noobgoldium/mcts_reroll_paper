#!/usr/bin/env python3
"""Hugging Face 데이터셋 저장소에서 merged CSV를 내려받는다.

git LFS 저장 용량(10GB)이 꽉 차서, mcts-csv-merge.yml 워크플로가 병합 결과를
더 이상 git에 커밋하지 않고 Hugging Face 데이터셋 repo에 올린다. 학습
워크플로(train-policy-slot.yml)는 각 stage 시작 시 이 스크립트로 필요한
CSV만 받아서 기존 --csv-dir 플랫 레이아웃(파일명만 보고 매칭)으로 맞춘다.

사용 예:
    python download_from_hf.py --repo-id ORG/NAME \
        --pattern "merged_v2/general/biscuit_tier_*_goal_*_merged.csv" \
        --out-dir merged_v2

HF_TOKEN 환경변수가 있으면 인증에 사용한다 (private repo에 필요).
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-id", required=True, help="Hugging Face 데이터셋 repo id")
    ap.add_argument("--pattern", required=True,
                     help="repo 내 경로에 대한 fnmatch 패턴 (예: merged_v2/general/*.csv)")
    ap.add_argument("--out-dir", required=True, help="내려받을 로컬 디렉터리 (평탄화해서 저장)")
    ap.add_argument("--repo-type", default="dataset")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    all_files = api.list_repo_files(args.repo_id, repo_type=args.repo_type)
    matched = sorted(f for f in all_files if fnmatch.fnmatch(f, args.pattern))
    if not matched:
        raise SystemExit(
            f"'{args.pattern}' 에 맞는 파일이 {args.repo_id}({args.repo_type}) 에 없습니다. "
            f"먼저 mcts-csv-merge.yml 로 병합·업로드했는지 확인하세요."
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in matched:
        local_path = hf_hub_download(
            repo_id=args.repo_id, repo_type=args.repo_type, filename=f, token=token,
        )
        dest = out_dir / Path(f).name
        shutil.copy(local_path, dest)
        print(f"{f} -> {dest}")

    print(f"{len(matched)}개 파일 다운로드 완료 → {out_dir}")


if __name__ == "__main__":
    main()
