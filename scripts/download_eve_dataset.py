# -*- coding: utf-8 -*-
"""
EVE Dataset Resumable Background Downloader
Target: \\192.168.1.23\ExternalSSD\Саша\ВКР\eve_dataset.zip
Source: 'eve-download-link' (User Environment Variable)
"""
import os
import sys
import time
import winreg
import urllib.request
import ssl

def get_env_user(var_name):
    if var_name in os.environ:
        return os.environ[var_name]
    try:
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment")
        val, _ = winreg.QueryValueEx(key, var_name)
        return val
    except Exception:
        return None

def download_eve():
    dest_path = r"\\192.168.1.23\ExternalSSD\Саша\ВКР\eve_dataset.zip"
    log_path = r"\\192.168.1.23\ExternalSSD\Саша\ВКР\download_eve.log"
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)

    url = get_env_user("eve-download-link")
    if not url:
        raise ValueError("Environment variable 'eve-download-link' is missing.")

    total_size = 206178062930 # Exact Content-Length from HEAD request

    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    def log(msg):
        timestamp = time.strftime("[%Y-%m-%d %H:%M:%S]")
        full_msg = f"{timestamp} {msg}"
        print(full_msg, flush=True)
        try:
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(full_msg + "\n")
        except Exception:
            pass

    log(f"Initializing download of EVE dataset: {total_size / (1024**3):.2f} GiB ({total_size:,} bytes)")
    log(f"Destination: {dest_path}")

    max_retries = 100
    retry_delay = 5

    while True:
        curr_bytes = 0
        if os.path.exists(dest_path):
            curr_bytes = os.path.getsize(dest_path)

        if curr_bytes >= total_size:
            log(f"Download already complete! File size matches: {curr_bytes:,} bytes.")
            break

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        }
        if curr_bytes > 0:
            headers["Range"] = f"bytes={curr_bytes}-{total_size - 1}"
            log(f"Resuming download from byte {curr_bytes:,} ({curr_bytes / (1024**3):.2f} GiB, {curr_bytes / total_size * 100:.2f}%)...")
        else:
            log("Starting initial download from byte 0...")

        req = urllib.request.Request(url, headers=headers)
        chunk_size = 4 * 1024 * 1024 # 4 MB buffer

        try:
            t_start = time.time()
            t_last_log = t_start
            bytes_since_start = 0

            with urllib.request.urlopen(req, context=ctx, timeout=60) as resp, open(dest_path, "ab" if curr_bytes > 0 else "wb") as out_f:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    curr_bytes += len(chunk)
                    bytes_since_start += len(chunk)

                    now = time.time()
                    if now - t_last_log >= 10.0:
                        elapsed = now - t_start
                        speed_mb = (bytes_since_start / (1024 * 1024)) / (elapsed + 1e-6)
                        pct = (curr_bytes / total_size) * 100.0
                        rem_bytes = max(0, total_size - curr_bytes)
                        eta_sec = rem_bytes / ((speed_mb * 1024 * 1024) + 1e-6)
                        eta_h = eta_sec / 3600.0
                        log(f"[{pct:5.2f}%] {curr_bytes / (1024**3):6.2f} / {total_size / (1024**3):.2f} GiB | Speed: {speed_mb:5.2f} MB/s | ETA: {eta_h:.1f} h")
                        t_last_log = now

            if curr_bytes >= total_size:
                log(f"Download finished successfully! Total written: {curr_bytes:,} bytes.")
                break
        except Exception as e:
            log(f"Connection interrupted: {e}. Retrying in {retry_delay} seconds...")
            time.sleep(retry_delay)

if __name__ == "__main__":
    download_eve()
