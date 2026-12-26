#!/usr/bin/env python3
"""Fetch explicitly pinned AWARESPAN model artifacts from the private GitHub registry.

No model is selected implicitly. Each downloadable artifact must be listed in
models/deployed/sources.json with an exact release tag, asset name, destination,
and expected SHA-256. Downloads are verified before an atomic destination swap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_REPO = "awarespan/model-registry"
API_ROOT = "https://api.github.com"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,150}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class FetchError(RuntimeError):
    pass


class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Do not forward the private-repository bearer token to a different host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            old_host = urllib.parse.urlparse(req.full_url).netloc
            new_host = urllib.parse.urlparse(newurl).netloc
            if old_host.lower() != new_host.lower():
                redirected.remove_header("Authorization")
        return redirected


def load_environment() -> dict[str, str]:
    values = dict(os.environ)
    env_file = values.get("AWARESPAN_ENV_FILE")
    if env_file:
        path = Path(env_file).expanduser()
        if path.is_file():
            for raw in path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[7:].lstrip()
                key, sep, value = line.partition("=")
                if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key.strip()):
                    continue
                key = key.strip()
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                    value = value[1:-1]
                values.setdefault(key, value)
    return values


def resolve_token(env: dict[str, str]) -> str:
    for key in ("AWARESPAN_MODEL_REGISTRY_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        if env.get(key, "").strip():
            return env[key].strip()
    gh = shutil.which("gh")
    if gh:
        result = subprocess.run(
            [gh, "auth", "token", "--hostname", "github.com"],
            capture_output=True, text=True, check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    raise FetchError(
        "Private registry authentication is missing. Supply a read-only "
        "AWARESPAN_MODEL_REGISTRY_TOKEN (or GH_TOKEN), or authenticate GitHub CLI."
    )


def opener_for(token: str):
    return urllib.request.build_opener(SafeRedirectHandler())


def request_bytes(url: str, token: str, accept: str) -> bytes:
    request = urllib.request.Request(
        url,
        headers={
            "Accept": accept,
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "AWARESPAN-model-fetcher/1.0",
        },
    )
    try:
        with opener_for(token).open(request, timeout=120) as response:
            content_type = response.headers.get("Content-Type", "").lower()
            data = response.read()
            if "application/json" in content_type and accept == "application/octet-stream":
                raise FetchError("GitHub returned JSON instead of the binary release asset.")
            return data
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 404):
            raise FetchError(
                f"GitHub registry request failed ({exc.code}); check the private-repo "
                "read permission, release tag, and token scope."
            ) from None
        raise FetchError(f"GitHub registry request failed ({exc.code}).") from None
    except urllib.error.URLError as exc:
        raise FetchError(f"Unable to reach GitHub registry: {exc.reason}") from None


def request_json(url: str, token: str) -> dict[str, Any]:
    try:
        return json.loads(request_bytes(url, token, "application/vnd.github+json"))
    except json.JSONDecodeError:
        raise FetchError("GitHub returned invalid JSON metadata.") from None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_destination(root: Path, raw: str) -> Path:
    relative = Path(raw)
    if relative.is_absolute() or not raw or ".." in relative.parts:
        raise FetchError(f"Artifact destination must be a safe relative path: {raw!r}")
    root = root.resolve()
    destination = (root / relative).resolve()
    if not destination.is_relative_to(root):
        raise FetchError(f"Artifact destination escapes the repository: {raw!r}")
    if destination.exists() and destination.is_symlink():
        raise FetchError(f"Refusing to replace symlink destination: {raw!r}")
    return destination


def checked_name(value: str, field: str) -> str:
    if not isinstance(value, str) or not NAME_RE.fullmatch(value):
        raise FetchError(f"Invalid {field} in model source manifest: {value!r}")
    return value


def release_and_manifest(repo: str, tag: str, token: str):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise FetchError(f"Invalid GitHub repository name: {repo!r}")
    checked_name(tag, "release tag")
    base = f"{API_ROOT}/repos/{repo}/releases/tags/{urllib.parse.quote(tag, safe='')}"
    release = request_json(base, token)
    if release.get("draft"):
        raise FetchError(f"Release {tag} is still a draft.")
    assets = {asset.get("name"): asset for asset in release.get("assets", [])}
    manifest_asset = assets.get("manifest.json")
    if not manifest_asset:
        raise FetchError(f"Release {tag} has no manifest.json asset.")
    manifest_data = request_bytes(manifest_asset["url"], token, "application/octet-stream")
    try:
        manifest = json.loads(manifest_data)
    except json.JSONDecodeError:
        raise FetchError(f"Release {tag} has an invalid manifest.json.") from None
    if manifest.get("schema") != 1 or manifest.get("release_tag") != tag:
        raise FetchError(f"Release {tag} manifest schema/tag does not match.")
    return release, assets, manifest


def download_asset(asset: dict[str, Any], token: str, destination: Path) -> None:
    url = asset.get("url")
    if not isinstance(url, str) or not url.startswith("https://api.github.com/"):
        raise FetchError("Release asset has an unexpected download URL.")
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/octet-stream",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "AWARESPAN-model-fetcher/1.0",
        },
    )
    expected_size = asset.get("size")
    received = 0
    try:
        with opener_for(token).open(request, timeout=120) as response:
            content_type = response.headers.get("Content-Type", "").lower()
            if "application/json" in content_type:
                raise FetchError("GitHub returned JSON instead of the binary release asset.")
            with destination.open("wb") as output:
                while True:
                    block = response.read(8 * 1024 * 1024)
                    if not block:
                        break
                    output.write(block)
                    received += len(block)
    except urllib.error.HTTPError as exc:
        raise FetchError(f"GitHub asset download failed ({exc.code}) for {asset.get('name')}.") from None
    except urllib.error.URLError as exc:
        raise FetchError(f"Unable to download release asset {asset.get('name')}: {exc.reason}") from None
    if isinstance(expected_size, int) and received != expected_size:
        raise FetchError(f"Release asset size mismatch for {asset.get('name')}.")


def fetch_entry(
    root: Path, repo: str, entry: dict[str, Any], token: str,
    cache_root: Path, dry_run: bool,
) -> None:
    model_id = entry.get("model_id", "unknown")
    tag = checked_name(entry.get("release_tag"), "release tag")
    asset_name = checked_name(entry.get("asset_name"), "artifact name")
    destination = safe_destination(root, entry.get("destination", ""))
    expected_sha = entry.get("sha256", "")
    if expected_sha and not SHA_RE.fullmatch(expected_sha):
        raise FetchError(f"{model_id}: expected sha256 must be 64 lowercase hex characters.")

    release, assets, manifest = release_and_manifest(repo, tag, token)
    if release.get("prerelease") and not entry.get("allow_prerelease", False):
        raise FetchError(
            f"{model_id}: {tag} is a pre-release. Set allow_prerelease=true only "
            "after reviewing its evaluation and rights."
        )
    records = [item for item in manifest.get("artifacts", []) if item.get("name") == asset_name]
    if len(records) != 1:
        raise FetchError(f"{model_id}: {asset_name} is missing or duplicated in manifest.json.")
    record = records[0]
    total_bytes = record.get("bytes")
    digest = record.get("sha256")
    parts = record.get("parts")
    if not isinstance(total_bytes, int) or total_bytes < 1 or not isinstance(digest, str) or not SHA_RE.fullmatch(digest):
        raise FetchError(f"{model_id}: invalid artifact size/checksum in registry manifest.")
    if expected_sha and digest != expected_sha:
        raise FetchError(f"{model_id}: registry SHA-256 does not match the pinned config SHA-256.")
    if not isinstance(parts, list) or not parts:
        raise FetchError(f"{model_id}: artifact has no parts in registry manifest.")

    for part in parts:
        checked_name(part.get("name"), "part name")
        if part["name"] not in assets:
            raise FetchError(f"{model_id}: release asset {part['name']} is missing.")
        if not isinstance(part.get("bytes"), int) or part["bytes"] < 1:
            raise FetchError(f"{model_id}: invalid part size for {part['name']}.")
        if not isinstance(part.get("sha256"), str) or not SHA_RE.fullmatch(part["sha256"]):
            raise FetchError(f"{model_id}: invalid part checksum for {part['name']}.")

    if destination.is_file() and sha256_file(destination) == digest:
        print(f"{model_id}: already present and verified at {destination}")
        return
    if dry_run:
        print(f"{model_id}: would fetch {repo}@{tag}:{asset_name} -> {destination} ({total_bytes} bytes)")
        return

    cache_root.mkdir(parents=True, exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="awarespan-fetch-", dir=cache_root) as temporary:
        temporary_path = Path(temporary)
        assembled = temporary_path / "assembled.bin"
        written = 0
        with assembled.open("wb") as output:
            for index, part in enumerate(parts, start=1):
                asset = assets[part["name"]]
                if asset.get("size") != part["bytes"]:
                    raise FetchError(f"{model_id}: release size mismatch for {part['name']}.")
                part_path = temporary_path / f"part-{index:04d}.bin"
                download_asset(asset, token, part_path)
                if sha256_file(part_path) != part["sha256"]:
                    raise FetchError(f"{model_id}: SHA-256 mismatch for {part['name']}.")
                with part_path.open("rb") as stream:
                    shutil.copyfileobj(stream, output, length=8 * 1024 * 1024)
                written += part_path.stat().st_size
        if written != total_bytes or sha256_file(assembled) != digest:
            raise FetchError(f"{model_id}: assembled artifact failed size/SHA-256 verification.")

        staged = destination.with_name(destination.name + ".download.tmp")
        if staged.exists() or staged.is_symlink():
            staged.unlink()
        shutil.copyfile(assembled, staged)
        os.chmod(staged, 0o600)
        os.replace(staged, destination)
    print(f"{model_id}: fetched and verified {destination} ({digest})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--config", type=Path, default=Path("models/deployed/sources.json"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    config_path = args.config if args.config.is_absolute() else root / args.config
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("schema_version") != 1:
            raise FetchError("Unsupported model source config schema_version.")
        baseline = config.get("baseline_artifacts", [])
        if not isinstance(baseline, list):
            raise FetchError("The baseline_artifacts field must be a list.")
        for item in baseline:
            if not isinstance(item, dict):
                raise FetchError("Every baseline artifact entry must be a JSON object.")
            model_id = item.get("model_id", "unknown")
            path = safe_destination(root, item.get("path", ""))
            expected = item.get("sha256", "")
            if not SHA_RE.fullmatch(expected):
                raise FetchError(f"{model_id}: baseline SHA-256 is missing or invalid.")
            if not path.is_file() or sha256_file(path) != expected:
                raise FetchError(f"{model_id}: baseline artifact is missing or failed SHA-256 verification at {path}.")
            print(f"{model_id}: baseline verified at {path}")
        entries = config.get("artifacts", [])
        if not isinstance(entries, list):
            raise FetchError("The artifacts field must be a list.")
        if not entries:
            print("No additional remote artifacts configured; baseline weights are supplied by the AWARESPAN source repository.")
            return 0
        env = load_environment()
        repo = env.get("AWARESPAN_MODEL_REGISTRY_REPO", config.get("registry_repo", DEFAULT_REPO))
        token = resolve_token(env)
        cache_root = Path(env.get("AWARESPAN_MODEL_CACHE_DIR", "~/.cache/awarespan/model-registry")).expanduser()
        for entry in entries:
            if not isinstance(entry, dict):
                raise FetchError("Every artifact source entry must be a JSON object.")
            fetch_entry(root, repo, entry, token, cache_root, args.dry_run)
        return 0
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Model artifact fetch failed: {exc}", file=sys.stderr)
        return 2
    except FetchError as exc:
        print(f"Model artifact fetch failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
