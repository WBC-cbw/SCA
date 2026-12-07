import sys, os, paramiko
HOST="10.49.38.242"; USER="ai4sci4"; PW="ai4sci4ai4sci4"
c=paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, username=USER, password=PW, timeout=20)
sf=c.open_sftp()
rem_root, loc_root, names = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(loc_root, exist_ok=True)
for n in names:
    rd=f"{rem_root}/{n}"; ld=os.path.join(loc_root,n)
    os.makedirs(ld, exist_ok=True)
    for f in sf.listdir_attr(rd):
        if f.filename in ("ckpt.pt",): continue
        rp=f"{rd}/{f.filename}"; lp=os.path.join(ld,f.filename)
        sf.get(rp, lp)
        print("got", n, f.filename, os.path.getsize(lp), flush=True)
sf.close(); c.close()
