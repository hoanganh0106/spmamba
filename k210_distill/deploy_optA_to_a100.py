#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Đóng gói mã nguồn Phương án A (A1, A2, A3) và nộp 3 job SLURM lên cụm DGX A100 (172.16.3.8).

Tuân thủ nghiêm ngặt quy tắc an toàn `AGENTS.md`:
- Chỉ tạo thư mục bundle mới `output_k210/optA_deploy_bundle/` ở local và 3 thư mục chạy mới
  trong `/home/user05/my_project/runs/` trên server; KHÔNG ghi đè hay xóa bất kỳ checkpoint/kmodel/job cũ nào.
- Chuyển mọi file `.slurm` và `.sh` sang ký tự xuống dòng LF (`\n`) chuẩn Linux trước khi đóng gói.

Cách chạy:
    python deploy_optA_to_a100.py
    python deploy_optA_to_a100.py --password "<mat_khau_user05>"
    python deploy_optA_to_a100.py --key ~/.ssh/id_ed25519
"""

from __future__ import annotations

import argparse
from datetime import datetime
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent

INCLUDE_FILES = [
    "distill_train.py",
    "eval_k210.py",
    "export_k210.py",
    "gb_feedback_probe.py",
    "configs/distill-k210-optA1-rsan-a100.yml",
    "configs/distill-k210-optA1-rsan-v2-a100.yml",
    "configs/distill-k210-optA2-hybrid-gru-a100.yml",
    "configs/distill-k210-optA2-conv12s-ft-a100.yml",
    "configs/distill-k210-optA3-css-t64-a100.yml",
    "train_optA1_rsan_a100.slurm",
    "train_optA1_rsan_v2_a100.slurm",
    "train_optA2_hybrid_gru_a100.slurm",
    "train_optA2_conv12s_ft_a100.slurm",
    "train_optA3_css_t64_a100.slurm",
    "eval_optA_test.slurm",
    "eval_ar_rgb_profile_test.slurm",
    "submit_optA_all3_a100.sh",
    "submit_optA1_v2_a100.sh",
    "submit_optA2_conv12s_ft_a100.sh",
]

INCLUDE_DIRS = [
    "k210_streaming",
    "look2hear",
    "k210_firmware/c",
]


def ensure_lf_on_disk() -> None:
    for rel in INCLUDE_FILES:
        if rel.endswith((".slurm", ".sh")):
            p = ROOT / rel
            raw = p.read_bytes()
            if b"\r\n" in raw:
                p.write_bytes(raw.replace(b"\r\n", b"\n"))


def build_bundle(bundle_path: Path) -> Path:
    ensure_lf_on_disk()
    bundle_path.parent.mkdir(parents=True, exist_ok=True)

    def _add_bytes(tf: tarfile.TarFile, arcname: str, data: bytes, mode: int = 0o644) -> None:
        info = tarfile.TarInfo(name=arcname)
        info.size = len(data)
        info.mode = mode
        tf.addfile(info, io.BytesIO(data))

    with tarfile.open(bundle_path, "w:gz") as tf:
        for rel in INCLUDE_FILES:
            src = ROOT / rel
            if not src.is_file():
                raise FileNotFoundError(f"Missing required file for bundle: {src}")
            raw = src.read_bytes()
            if rel.endswith((".slurm", ".sh", ".py", ".yml")):
                raw = raw.replace(b"\r\n", b"\n")
            mode = 0o755 if rel.endswith((".sh", ".slurm")) else 0o644
            _add_bytes(tf, rel, raw, mode=mode)

        for drel in INCLUDE_DIRS:
            dpath = ROOT / drel
            for fp in sorted(dpath.rglob("*")):
                if not fp.is_file():
                    continue
                if "__pycache__" in fp.parts or fp.suffix in (".pyc", ".dll", ".so", ".o"):
                    continue
                arc = fp.relative_to(ROOT).as_posix()
                raw = fp.read_bytes()
                if fp.suffix in (".py", ".c", ".h", ".sh", ".slurm", ".yml"):
                    raw = raw.replace(b"\r\n", b"\n")
                _add_bytes(tf, arc, raw, mode=0o644)

    return bundle_path


def _win_to_wsl_path(win_path: Path) -> str:
    resolved = win_path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    tail = resolved.as_posix().split(":/", 1)[-1]
    return f"/mnt/{drive}/{tail}"


def _probe_wsl_ssh_target(
    host: str,
    user: str,
    port: int,
) -> tuple[list[str], str] | None:
    """Tìm cặp `(wsl_prefix, key_path)` có thể SSH BatchMode tới `user@host:port` trên máy Windows + WSL."""
    if os.name != "nt" or shutil.which("wsl") is None:
        return None
    try:
        raw = subprocess.run(
            ["wsl", "-l", "-q"],
            capture_output=True,
            timeout=5,
            check=False,
        ).stdout.decode("utf-16-le", errors="ignore")
    except Exception:
        return None

    distros = [d.strip().strip("\x00") for d in raw.splitlines() if d.strip().strip("\x00")]
    if "Ubuntu-22.04" in distros:
        distros = ["Ubuntu-22.04"] + [d for d in distros if d != "Ubuntu-22.04"]

    for distro in distros:
        try:
            find_res = subprocess.run(
                [
                    "wsl", "-d", distro, "-e", "/bin/sh", "-c",
                    "for d in /home/* /root; do "
                    "for k in id_ed25519 id_rsa; do "
                    "[ -f \"$d/.ssh/$k\" ] && printf '%s|%s\\n' \"$(basename \"$d\")\" \"$d/.ssh/$k\"; "
                    "done; done",
                ],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
        except Exception:
            continue
        for line in find_res.stdout.splitlines():
            if "|" not in line:
                continue
            wsl_user, wsl_key = line.strip().split("|", 1)
            if wsl_user == "ssh":
                wsl_user = "root"
            prefix = ["wsl", "-d", distro, "-u", wsl_user, "-e"]
            probe = subprocess.run(
                [
                    *prefix, "/usr/bin/ssh",
                    "-o", "BatchMode=yes",
                    "-o", "StrictHostKeyChecking=accept-new",
                    "-o", "ConnectTimeout=8",
                    "-p", str(port),
                    "-i", wsl_key,
                    f"{user}@{host}",
                    "echo SSH_OK",
                ],
                capture_output=True,
                text=True,
                timeout=12,
                check=False,
            )
            if probe.returncode == 0 and "SSH_OK" in probe.stdout:
                return prefix, wsl_key
    return None


def _target_spec(target: str, runs_root: str, tag: str) -> tuple[str, list[str]]:
    if target == "a1_v2":
        return "submit_optA1_v2_a100.sh", [f"{runs_root}/k210-optA1-rsan-v2-{tag}"]
    if target == "a2_ft12s":
        return "submit_optA2_conv12s_ft_a100.sh", [f"{runs_root}/k210-optA2-conv12s-ft-{tag}"]
    return (
        "submit_optA_all3_a100.sh",
        [
            f"{runs_root}/k210-optA1-rsan-{tag}",
            f"{runs_root}/k210-optA2-hybrid-gru-{tag}",
            f"{runs_root}/k210-optA3-css-t64-{tag}",
        ],
    )


def _load_wsl_private_key_txt() -> str | None:
    """Đọc khóa SSH từ WSL sang Windows Python Paramiko khi WSL2 NAT bị mất route Tailscale."""
    if os.name != "nt" or shutil.which("wsl") is None:
        return None
    for cand_user, cand_path in [("hoanganh", "/home/hoanganh/.ssh/id_ed25519"), ("root", "/root/.ssh/id_ed25519")]:
        try:
            res = subprocess.run(
                ["wsl", "-d", "Ubuntu-22.04", "-u", cand_user, "-e", "/bin/cat", cand_path],
                capture_output=True,
                text=True,
                timeout=6,
                check=False,
            )
            if res.returncode == 0 and "PRIVATE KEY" in res.stdout:
                return res.stdout
        except Exception:
            continue
    return None


def _deploy_via_wsl_openssh(
    wsl_prefix: list[str],
    wsl_key: str,
    bundle_path: Path,
    host: str,
    user: str,
    port: int,
    tag: str,
    check_only: bool = False,
    target: str = "all3",
    stage_only: bool = False,
) -> int:
    ssh_base = [
        *wsl_prefix, "/usr/bin/ssh",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=10",
        "-p", str(port),
        "-i", wsl_key,
        f"{user}@{host}",
    ]
    if check_only:
        remote_check = (
            "export PATH=/usr/local/bin:/usr/bin:/bin:/cm/shared/apps/slurm/21.08.8/bin:$PATH; "
            "export SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm-hust/slurm.conf; "
            "echo \"[SSH OK] $(whoami)@$(hostname) ($(date -Is))\"; "
            f"squeue -u {user}"
        )
        res = subprocess.run([*ssh_base, remote_check], text=True, check=False)
        return res.returncode

    runs_root = f"/home/{user}/my_project/runs"
    submit_script_name, target_dirs = _target_spec(target, runs_root, tag)
    remote_stage = f"/home/{user}/my_project/runs/optA_bundles"
    remote_tar = f"{remote_stage}/optA_code_{tag}.tar.gz"
    remote_sh = f"{remote_stage}/{Path(submit_script_name).stem}_{tag}.sh"
    guard_paths = " ".join(f'"{p}"' for p in [remote_tar, remote_sh, *target_dirs])
    guard_cmd = (
        f"mkdir -p {remote_stage} && "
        f"for p in {guard_paths}; do "
        "if [ -e \"$p\" ]; then echo \"ERROR: Remote path already exists (refusing overwrite): $p\" >&2; exit 2; fi; "
        "done"
    )
    guard_res = subprocess.run([*ssh_base, guard_cmd], text=True, check=False)
    if guard_res.returncode != 0:
        return guard_res.returncode
    scp_base = [
        *wsl_prefix, "/usr/bin/scp",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-P", str(port),
        "-i", wsl_key,
    ]
    wsl_bundle = _win_to_wsl_path(bundle_path)
    wsl_sh = _win_to_wsl_path(ROOT / submit_script_name)
    print(f"[WSL-SCP] Uploading {bundle_path.name} -> {remote_tar}")
    subprocess.run([*scp_base, wsl_bundle, f"{user}@{host}:{remote_tar}"], check=True)
    subprocess.run([*scp_base, wsl_sh, f"{user}@{host}:{remote_sh}"], check=True)

    env_prefix = "NO_SUBMIT=1 " if stage_only else ""
    cmd = f"chmod +x {remote_sh} && {env_prefix}bash {remote_sh} {remote_tar} {tag}"
    print(f"[SLURM] Executing: {cmd}")
    res = subprocess.run([*ssh_base, cmd], text=True, check=False)
    return res.returncode


def deploy_and_submit(
    bundle_path: Path | None,
    host: str,
    user: str,
    port: int,
    key_file: str | None,
    password: str | None,
    tag: str,
    check_only: bool = False,
    target: str = "all3",
    stage_only: bool = False,
) -> int:
    paramiko_err: Exception | None = None
    try:
        import paramiko

        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        connect_kwargs: dict = {
            "hostname": host,
            "port": port,
            "username": user,
            "timeout": 10,
            "allow_agent": True,
            "look_for_keys": key_file is None and password is None,
        }
        if key_file:
            connect_kwargs["key_filename"] = os.path.expanduser(key_file)
        elif password:
            connect_kwargs["password"] = password
        else:
            wsl_key_txt = _load_wsl_private_key_txt()
            if wsl_key_txt:
                connect_kwargs["pkey"] = paramiko.Ed25519Key.from_private_key(io.StringIO(wsl_key_txt))
                connect_kwargs["look_for_keys"] = False
                connect_kwargs["allow_agent"] = False

        print(f"[SSH] Connecting to {user}@{host}:{port} ...")
        client.connect(**connect_kwargs)
        try:
            if check_only:
                check_cmd = (
                    "export PATH=/usr/local/bin:/usr/bin:/bin:/cm/shared/apps/slurm/21.08.8/bin:$PATH; "
                    "export SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm-hust/slurm.conf; "
                    f"echo \"[SSH OK] $(whoami)@$(hostname) ($(date -Is))\"; squeue -u {user}"
                )
                _, stdout, stderr = client.exec_command(check_cmd)
                rc = stdout.channel.recv_exit_status()
                out_txt = stdout.read().decode("utf-8", errors="replace")
                err_txt = stderr.read().decode("utf-8", errors="replace")
                if out_txt:
                    print(out_txt.rstrip())
                if err_txt:
                    print(err_txt.rstrip())
                return rc

            assert bundle_path is not None
            runs_root = f"/home/{user}/my_project/runs"
            submit_script_name, target_dirs = _target_spec(target, runs_root, tag)
            remote_stage = f"/home/{user}/my_project/runs/optA_bundles"
            remote_tar = f"{remote_stage}/optA_code_{tag}.tar.gz"
            remote_sh = f"{remote_stage}/{Path(submit_script_name).stem}_{tag}.sh"
            guard_paths = " ".join(f'"{p}"' for p in [remote_tar, remote_sh, *target_dirs])
            guard_cmd = (
                f"mkdir -p {remote_stage} && "
                f"for p in {guard_paths}; do "
                "if [ -e \"$p\" ]; then echo \"ERROR: Remote path already exists (refusing overwrite): $p\" >&2; exit 2; fi; "
                "done"
            )
            _, out, err = client.exec_command(guard_cmd)
            if out.channel.recv_exit_status() != 0:
                raise RuntimeError(err.read().decode("utf-8", errors="replace"))

            sftp = client.open_sftp()
            try:
                print(f"[SFTP] Uploading {bundle_path.name} -> {remote_tar}")
                sftp.put(str(bundle_path), remote_tar)
                sftp.put(str(ROOT / submit_script_name), remote_sh)
                sftp.chmod(remote_sh, 0o755)
            finally:
                sftp.close()

            env_prefix = "NO_SUBMIT=1 " if stage_only else ""
            cmd = f"{env_prefix}bash {remote_sh} {remote_tar} {tag}"
            print(f"[SLURM] Executing: {cmd}")
            _, stdout, stderr = client.exec_command(cmd)
            rc = stdout.channel.recv_exit_status()
            out_txt = stdout.read().decode("utf-8", errors="replace")
            err_txt = stderr.read().decode("utf-8", errors="replace")
            if out_txt:
                print(out_txt.rstrip())
            if err_txt:
                print(err_txt.rstrip())
            return rc
        finally:
            client.close()
    except Exception as exc:
        paramiko_err = exc
        if password or key_file:
            raise

    wsl_target = _probe_wsl_ssh_target(host=host, user=user, port=port)
    if wsl_target is not None:
        wsl_prefix, wsl_key = wsl_target
        print(f"[WSL-SSH] Fallback authenticated via {' '.join(wsl_prefix)} ({wsl_key})")
        if not check_only and bundle_path is None:
            raise ValueError("bundle_path is required when check_only=False")
        return _deploy_via_wsl_openssh(
            wsl_prefix=wsl_prefix,
            wsl_key=wsl_key,
            bundle_path=bundle_path or Path("."),
            host=host,
            user=user,
            port=port,
            tag=tag,
            check_only=check_only,
            target=target,
            stage_only=stage_only,
        )
    assert paramiko_err is not None
    raise paramiko_err


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & submit Option A (A1, A2, A3) SLURM jobs on DGX A100")
    ap.add_argument("--host", default="172.16.3.8")
    ap.add_argument("--port", type=int, default=22)
    ap.add_argument("--user", default="user05")
    ap.add_argument("--key", default=os.environ.get("DGX_SSH_KEY"))
    ap.add_argument("--password", default=os.environ.get("DGX_SSH_PASSWORD"))
    ap.add_argument("--tag", default=datetime.now().strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--bundle", default=None, help="Tái sử dụng file .tar.gz có sẵn (không tạo/ghi đè bundle mới)")
    ap.add_argument("--out_bundle", default=None, help="Đường dẫn tạo bundle mới (mặc định gắn tag để không ghi đè)")
    ap.add_argument("--bundle_only", action="store_true")
    ap.add_argument("--check_only", action="store_true", help="Chỉ kiểm tra kết nối SSH & hàng đợi squeue trên A100")
    ap.add_argument(
        "--stage_only",
        action="store_true",
        help="Giải nén sẵn mã nguồn lên thư mục run mới trên A100 nhưng KHÔNG gọi sbatch",
    )
    ap.add_argument(
        "--target",
        choices=("all3", "a1_v2", "a2_ft12s"),
        default="all3",
        help="Chọn gói triển khai (`all3`, `a1_v2`, hoặc `a2_ft12s` cho fine-tune hội thoại 12s của A2)",
    )
    args = ap.parse_args()

    ensure_lf_on_disk()
    if args.check_only:
        try:
            return deploy_and_submit(
                bundle_path=None,
                host=args.host,
                user=args.user,
                port=args.port,
                key_file=args.key,
                password=args.password,
                tag=args.tag,
                check_only=True,
            )
        except Exception as exc:
            print(f"[SSH ERROR] Không thể đăng nhập {args.user}@{args.host}:{args.port}: {type(exc).__name__}: {exc}")
            return 2

    if args.bundle:
        out_bundle = Path(args.bundle).resolve()
        if not out_bundle.is_file():
            raise FileNotFoundError(f"--bundle not found: {out_bundle}")
        print(f"[BUNDLE REUSE] {out_bundle} ({out_bundle.stat().st_size:,} bytes)")
    else:
        if args.out_bundle:
            out_bundle = Path(args.out_bundle).resolve()
        else:
            cand = ROOT / "output_k210" / "optA_deploy_bundle" / "optA_code_bundle.tar.gz"
            if cand.exists():
                cand = ROOT / "output_k210" / "optA_deploy_bundle" / f"optA_code_{args.tag}.tar.gz"
            out_bundle = cand
        if out_bundle.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing bundle in output_k210 per AGENTS.md: {out_bundle}"
            )
        build_bundle(out_bundle)
        print(f"[BUNDLE OK] {out_bundle} ({out_bundle.stat().st_size:,} bytes)")
    if args.bundle_only:
        return 0

    try:
        return deploy_and_submit(
            bundle_path=out_bundle,
            host=args.host,
            port=args.port,
            user=args.user,
            key_file=args.key,
            password=args.password,
            tag=args.tag,
            target=args.target,
            stage_only=args.stage_only,
        )
    except Exception as exc:
        print(f"[SSH ERROR] Không thể đăng nhập {args.user}@{args.host}:{args.port}: {type(exc).__name__}: {exc}")
        print(
            "[READY] Gói mã nguồn & 3 script SLURM đã sẵn sàng. "
            "Chạy lại với `--password <mat_khau>` hoặc `--key <ssh_key>` để nộp tự động."
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
