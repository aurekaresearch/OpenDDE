# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
"""Download utilities for OpenDDE."""

import logging
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from os.path import exists as opexists
from typing import Any
from urllib.parse import urlsplit

import requests

from opendde.config.dependency_url import CHECKPOINT_FILES, URL

logger = logging.getLogger(__name__)
_DOWNLOAD_ATTEMPTS = 3
_DOWNLOAD_CHUNK_SIZE = 1024 * 1024
_DOWNLOAD_TIMEOUT = (30, 300)


def progress_callback(block_num: int, block_size: int, total_size: int) -> None:
    """
    Callback for tracking download progress.

    Args:
        block_num: Current block number.
        block_size: Size of each block in bytes.
        total_size: Total file size in bytes.
    """
    downloaded = block_num * block_size
    if total_size <= 0:
        print(f"\rDownloaded {downloaded} bytes", end="", flush=True)
        return

    percent = min(100, downloaded * 100 / total_size)
    bar_length = 30
    filled_length = int(bar_length * percent // 100)
    bar = "=" * filled_length + "-" * (bar_length - filled_length)

    status = f"\r[{bar}] {percent:.1f}%"
    print(status, end="", flush=True)

    if downloaded >= total_size:
        print()


def _decompress_zst(zst_path: str, output_path: str, source_url: str) -> None:
    """Decompress a .zst archive using python-zstandard or the zstd binary."""
    try:
        import zstandard as zstd
    except ImportError:
        zstd = None

    if zstd is not None:
        try:
            with (
                open(zst_path, "rb") as compressed,
                open(output_path, "wb") as output,
            ):
                zstd.ZstdDecompressor().copy_stream(compressed, output)
            return
        except Exception as e:
            if opexists(output_path):
                os.remove(output_path)
            raise RuntimeError(
                f"Failed to decompress .zst archive downloaded from {source_url} "
                f"to {output_path}: {e}"
            ) from e

    zstd_binary = shutil.which("zstd")
    if zstd_binary is None:
        raise RuntimeError(
            f"Downloaded {source_url} is a .zst archive. Install the `zstd` "
            "command or the optional Python `zstandard` package, or download "
            f"and decompress it manually to {output_path}."
        )

    try:
        subprocess.run(
            [zstd_binary, "-d", "-f", "-o", output_path, zst_path], check=True
        )
    except Exception as e:
        if opexists(output_path):
            os.remove(output_path)
        raise RuntimeError(
            f"Failed to decompress .zst archive downloaded from {source_url} "
            f"to {output_path}: {e}"
        ) from e


def _should_decompress_zst(tos_url: str, checkpoint_path: str) -> bool:
    return urlsplit(tos_url).path.endswith(".zst") and not checkpoint_path.endswith(
        ".zst"
    )


def _retrieve_url(source_url: str, destination: str) -> None:
    """Retrieve a URL with bounded retries for interrupted transfers."""
    for attempt in range(1, _DOWNLOAD_ATTEMPTS + 1):
        try:
            with requests.get(
                source_url,
                stream=True,
                timeout=_DOWNLOAD_TIMEOUT,
            ) as response:
                response.raise_for_status()
                total_size = int(response.headers.get("content-length", -1))
                downloaded = 0
                with open(destination, "wb") as destination_file:
                    for chunk in response.iter_content(chunk_size=_DOWNLOAD_CHUNK_SIZE):
                        if not chunk:
                            continue
                        destination_file.write(chunk)
                        downloaded += len(chunk)
                        progress_callback(downloaded, 1, total_size)
                if total_size >= 0 and downloaded != total_size:
                    raise requests.exceptions.ChunkedEncodingError(
                        f"retrieval incomplete: got {downloaded} out of "
                        f"{total_size} bytes"
                    )
                if total_size < 0:
                    print()
            return
        except requests.RequestException as error:
            try:
                os.remove(destination)
            except FileNotFoundError:
                pass
            if attempt == _DOWNLOAD_ATTEMPTS:
                raise
            logger.warning(
                "Download from %s was interrupted (%s); retrying (%d/%d).",
                source_url,
                error,
                attempt + 1,
                _DOWNLOAD_ATTEMPTS,
            )


@contextmanager
def _temporary_download_path(checkpoint_path: str, *, suffix: str) -> Iterator[str]:
    """Create and clean up a staging file beside the final destination."""
    destination_dir = os.path.dirname(os.path.abspath(checkpoint_path))
    destination_name = os.path.basename(checkpoint_path)
    fd, temporary_path = tempfile.mkstemp(
        prefix=f".{destination_name}.", suffix=suffix, dir=destination_dir
    )
    os.close(fd)
    try:
        yield temporary_path
    finally:
        try:
            os.remove(temporary_path)
        except FileNotFoundError:
            pass


def download_from_url(source_url: str, destination: str) -> None:
    """Download a file (decompressing a .zst source) and move it into place."""
    with _temporary_download_path(destination, suffix=".part") as staged_path:
        if _should_decompress_zst(source_url, destination):
            with _temporary_download_path(
                destination, suffix=".download.zst"
            ) as compressed_path:
                _retrieve_url(source_url, compressed_path)
                _decompress_zst(compressed_path, staged_path, source_url)
        else:
            _retrieve_url(source_url, staged_path)
        os.replace(staged_path, destination)


def resolve_checkpoint_path(configs: Any) -> str:
    """
    Resolve the checkpoint path from configuration.

    Args:
        configs: Configuration object.

    Returns:
        Full path to the checkpoint file.
    """
    checkpoint_path = configs.get("load_checkpoint_path", "")
    if checkpoint_path:
        return checkpoint_path
    checkpoint_file = CHECKPOINT_FILES.get(
        configs.model_name, f"{configs.model_name}.pt"
    )
    return os.path.join(configs.load_checkpoint_dir, checkpoint_file)


def download_inference_cache(configs: Any) -> None:
    """Download the CCD files, and the template release data when templates are
    used, if they are missing."""
    assets = {
        name: configs["data"][name]
        for name in ("ccd_components_file", "ccd_components_rdkit_mol_file")
    }
    if configs.use_template:
        for name in ("obsolete_pdbs_path", "release_dates_path"):
            assets[name] = configs["data"]["template"][name]
    for name, path in assets.items():
        if opexists(path):
            continue
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        logger.info("Downloading %s from %s to %s", name, URL[name], path)
        download_from_url(URL[name], path)
