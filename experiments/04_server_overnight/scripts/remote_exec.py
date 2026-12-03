#!/usr/bin/env python3
"""在 10.49.38.242 上执行一条命令（paramiko，密码从环境变量 RP 读）。

用法: RP=... python remote_exec.py "hostname; nvidia-smi -L"
可选环境变量: RH(host, 默认 10.49.38.242) RU(user, 默认 ai4sci4) RT(timeout s, 默认 120)
"""
import os, sys, paramiko

host = os.environ.get("RH", "10.49.38.242")
user = os.environ.get("RU", "ai4sci4")
pw = os.environ["RP"]
timeout = int(os.environ.get("RT", "120"))
cmd = sys.argv[1] if len(sys.argv) > 1 else "hostname; whoami"

cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect(host, port=22, username=user, password=pw, timeout=20,
            banner_timeout=30, auth_timeout=30, look_for_keys=False, allow_agent=False)
stdin, stdout, stderr = cli.exec_command(cmd, timeout=timeout)
out = stdout.read().decode("utf-8", "replace")
err = stderr.read().decode("utf-8", "replace")
rc = stdout.channel.recv_exit_status()
sys.stdout.write(out)
if err.strip():
    sys.stderr.write("[stderr]\n" + err[-3000:])
print(f"[exit] {rc}")
cli.close()
