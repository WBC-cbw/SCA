import sys, paramiko, os
c=paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect("10.49.38.242", username="ai4sci4", password="ai4sci4ai4sci4", timeout=20)
sf=c.open_sftp()
src,dst=sys.argv[1],sys.argv[2]
sf.put(src,dst); sf.chmod(dst,0o755)
print("put ok", dst, os.path.getsize(src))
sf.close(); c.close()
