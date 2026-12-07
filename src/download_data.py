"""
NCBI GEO Dataset Downloader for cfDNA 5hmC Studies.

Provides automated fetching, progress monitoring, and decompression of
series matrix and supplementary files for GEO accessions (e.g., GSE89570).
"""

import gzip
import shutil
import sys
from pathlib import Path
from typing import Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def _download_file_with_progress(url: str, dest_path: Path, chunk_size: int = 1024 * 1024) -> None:
    """
    Download a remote URL to dest_path with download progress feedback.
    """
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 (Bioinformatics Pipeline)"})
    with urlopen(req) as response:
        total_size = response.getheader("Content-Length")
        total_size = int(total_size) if total_size is not None else None

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        downloaded = 0
        with open(dest_path, "wb") as out_file:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                out_file.write(chunk)
                downloaded += len(chunk)
                if total_size:
                    percent = (downloaded / total_size) * 100
                    mb_down = downloaded / (1024 * 1024)
                    mb_total = total_size / (1024 * 1024)
                    sys.stdout.write(
                        f"\r  -> Downloading {dest_path.name}: {percent:.1f}% ({mb_down:.1f}/{mb_total:.1f} MB)"
                    )
                else:
                    mb_down = downloaded / (1024 * 1024)
                    sys.stdout.write(f"\r  -> Downloading {dest_path.name}: {mb_down:.1f} MB")
                sys.stdout.flush()
    print()


def _decompress_gzip(gz_path: Path, target_path: Optional[Path] = None) -> Path:
    """
    Decompress a .gz archive to a flat file.
    """
    if target_path is None:
        target_path = gz_path.with_suffix("")
    print(f"  -> Decompressing {gz_path.name} to {target_path.name}...")
    with gzip.open(gz_path, "rb") as f_in:
        with open(target_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
    return target_path


def download_geo_dataset(
    accession: str = "GSE89570",
    output_dir: str = "data/raw/",
    decompress: bool = True,
) -> Path:
    """
    Download series matrix and metadata files for a given GEO accession from NCBI GEO FTP.

    Args:
        accession: GEO accession string (e.g., 'GSE89570').
        output_dir: Target local directory to save the files.
        decompress: If True, decompress downloaded .gz files.

    Returns:
        Path to the downloaded (and decompressed) series matrix file.

    Raises:
        RuntimeError: If download fails and manual fallback is required.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # GEO FTP URL conventions:
    # Series matrix: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE89nnn/GSE89570/matrix/GSE89570_series_matrix.txt.gz
    prefix = accession[:5] + "nnn" if len(accession) >= 5 else accession + "nnn"
    matrix_filename = f"{accession}_series_matrix.txt.gz"
    geo_matrix_url = (
        f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{accession}/matrix/{matrix_filename}"
    )

    dest_gz = out_dir / matrix_filename
    final_file = out_dir / f"{accession}_series_matrix.txt"

    print(f"[GEO DOWNLOADER] Starting fetch for accession: {accession}")
    print(f"  Remote URL: {geo_matrix_url}")
    print(f"  Destination directory: {out_dir.resolve()}")

    if final_file.exists():
        print(f"[INFO] Uncompressed file already exists: {final_file}. Skipping download.")
        return final_file

    try:
        _download_file_with_progress(geo_matrix_url, dest_gz)
        if decompress:
            uncompressed = _decompress_gzip(dest_gz, final_file)
            return uncompressed
        return dest_gz

    except (HTTPError, URLError, Exception) as exc:
        manual_url = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={accession}"
        ftp_page = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{accession}/"
        error_msg = (
            f"\n[ERROR] Failed to download {accession} directly from GEO FTP: {exc}\n"
            f"FALLBACK / MANUAL DOWNLOAD INSTRUCTIONS:\n"
            f"  1. Visit the NCBI GEO record at: {manual_url}\n"
            f"  2. Or browse FTP directory directly: {ftp_page}\n"
            f"  3. Download '{matrix_filename}' and supplementary matrices.\n"
            f"  4. Place files in '{out_dir.resolve()}/' and re-run.\n"
            f"NOTE: For offline development, use 'python -m src.generate_mock_data' instead."
        )
        print(error_msg, file=sys.stderr)
        raise RuntimeError(error_msg) from exc


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download GEO series matrix files.")
    parser.add_argument(
        "--accession",
        type=str,
        default="GSE89570",
        help="NCBI GEO accession (default: GSE89570)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/raw/",
        help="Local directory for raw data",
    )
    args = parser.parse_args()

    try:
        download_geo_dataset(accession=args.accession, output_dir=args.output_dir)
    except RuntimeError:
        sys.exit(1)
