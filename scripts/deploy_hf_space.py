#!/usr/bin/env python3
"""Deploy the ESG-BERT Analyzer app to a Hugging Face Space.

Creates the Space (if it doesn't exist yet) and uploads ``app.py``,
``requirements.txt``, and the ``src/`` package, plus a Space-specific
``README.md`` with the YAML metadata Hugging Face needs to run it as a
Gradio SDK Space.

Requires a Hugging Face access token with write access (create one at
https://huggingface.co/settings/tokens).

Usage:
    export HF_TOKEN=hf_...
    python scripts/deploy_hf_space.py --space your-username/esg-bert-analyzer

Add --private to create/keep the Space private.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SPACE_README_TEMPLATE = """---
title: ESG BERT Analyzer
emoji: 🏦
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: {gradio_version}
app_file: app.py
pinned: false
---

# 🏦 ESG-BERT Analyzer

Classifies corporate disclosure text into **Environmental**, **Social**,
**Governance**, or **None** using a FinBERT-family financial LLM
(`yiyanghkust/finbert-esg`), optionally fine-tuned further with LoRA.

Source: https://github.com/{github_slug}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--space", required=True, help="Target Space id, e.g. your-username/esg-bert-analyzer")
    parser.add_argument("--private", action="store_true", help="Create/keep the Space private")
    parser.add_argument("--github-slug", default="<your-username>/esg-bert-analyzer", help="GitHub repo slug to link in the Space README")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("ERROR: set the HF_TOKEN environment variable to a Hugging Face write token.", file=sys.stderr)
        sys.exit(1)

    from huggingface_hub import HfApi
    import gradio

    api = HfApi(token=token)

    print(f"Creating/validating Space {args.space} ...")
    api.create_repo(
        repo_id=args.space,
        repo_type="space",
        space_sdk="gradio",
        private=args.private,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        readme = SPACE_README_TEMPLATE.format(gradio_version=gradio.__version__, github_slug=args.github_slug)
        (tmp_path / "README.md").write_text(readme)

        for name in ["app.py", "requirements.txt"]:
            (tmp_path / name).write_bytes((REPO_ROOT / name).read_bytes())

        src_dest = tmp_path / "src"
        src_dest.mkdir()
        for path in (REPO_ROOT / "src").rglob("*.py"):
            rel = path.relative_to(REPO_ROOT / "src")
            dest = src_dest / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(path.read_bytes())

        print("Uploading files to the Space ...")
        api.upload_folder(
            repo_id=args.space,
            repo_type="space",
            folder_path=str(tmp_path),
        )

    print(f"Done. View it at: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
