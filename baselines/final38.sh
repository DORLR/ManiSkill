#!/bin/bash
cd /mnt/storage2/qingxin/agent_work
D=/mnt/storage3/qingxin/dreamin_v2_container_backup_2026-12-13; H=root@connect.weste.seetacloud.com
S="ssh -i /mnt/storage2/qingxin/keys/autodl_weste -o IdentitiesOnly=yes -o UserKnownHostsFile=/mnt/storage2/qingxin/keys/known_hosts -p 51516 -o ServerAliveInterval=30"
rsync -a --partial -e "$S" --exclude main31/dv3_s0/replay --exclude "resume/" $H:/root/autodl-tmp/bl_runs/ $D/bl_runs/; echo "resync bl_runs rc=$?"
rsync -a -e "$S" $H:/root/autodl-tmp/JOBS.md $D/top/; echo "resync JOBS rc=$?"
rsync -a -e "$S" $H:/root/autodl-tmp/bi2_v31/ $D/bi2_v31/; echo "resync code rc=$?"
rm -f $D/VERIFY_summary.txt
for p in top bl_runs bi2_v31 blind_insertion_v2; do bash verify38.sh $p; done
echo "final38 done $(date)"
