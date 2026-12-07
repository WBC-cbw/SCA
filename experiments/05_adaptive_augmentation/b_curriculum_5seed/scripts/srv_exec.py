import sys, paramiko, os
HOST=os.environ.get("SRV_HOST","10.49.38.242")
USER=os.environ.get("SRV_USER","ai4sci4")
PW=os.environ.get("SRV_PW","ai4sci4")
c=paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, username=USER, password=PW, timeout=20, banner_timeout=20, auth_timeout=20)
cmd=sys.argv[1]
si,so,se=c.exec_command(cmd, timeout=int(os.environ.get("SRV_TIMEOUT","120")))
out=so.read().decode("utf-8","replace"); err=se.read().decode("utf-8","replace")
rc=so.channel.recv_exit_status()
print("EXIT", rc); print(out); print("STDERR:", err[:2000])
c.close()
