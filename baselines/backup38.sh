#!/bin/bash
# HANDOFF 38.3: back up the AutoDL container to rs2 storage3 (pull over ssh). Phase a: bl_runs (no DV3 replay, no
# resume states) + top-level tables/JOBS; b: bi2_v31 code + git bundle of the baseline repo history (rs2); c: DreamIn v2.
# Stops if storage3 would drop below 30 GB free. Re-runnable (rsync); verification is a separate step (verify38.sh).
set -u
D=/mnt/storage3/qingxin/dreamin_v2_container_backup_2026-12-13; H=root@connect.weste.seetacloud.com
S="ssh -i /mnt/storage2/qingxin/keys/autodl_weste -o IdentitiesOnly=yes -o UserKnownHostsFile=/mnt/storage2/qingxin/keys/known_hosts -p 51516 -o ServerAliveInterval=30"
free_gb() { df -B1G --output=avail /mnt/storage3 | tail -1; }
guard() { (( $(free_gb) - $1 >= 30 )) || { echo "STOP: storage3 free $(free_gb) GB, need $1 GB more"; exit 2; }; }
mkdir -p $D/top $D/bl_runs $D/bi2_v31 $D/blind_insertion_v2
echo "start $(date)"; guard 6
rsync -a --partial -e "$S" --exclude main31/dv3_s0/replay --exclude "resume/" $H:/root/autodl-tmp/bl_runs/ $D/bl_runs/; echo "a bl_runs rc=$? $(date)"
rsync -a -e "$S" $H:/root/autodl-tmp/JOBS.md $H:/root/autodl-tmp/dreamin_reference.csv $H:/root/autodl-tmp/dreamin_reference_v35.csv \
  $H:/root/autodl-tmp/dreamin_reference_v36.csv $H:/root/autodl-tmp/dreamin_reference_v37.csv $D/top/; echo "a top rc=$?"
rsync -a --partial -e "$S" $H:/root/autodl-tmp/bi2_v31/ $D/bi2_v31/; echo "b code rc=$? $(date)"
git -C /mnt/storage2/qingxin/agent_work/blind_insertion_v2 bundle create $D/blind_insertion_v2_repo_history.bundle --all; echo "b bundle rc=$?"
guard 15
rsync -a --partial -e "$S" $H:/root/autodl-tmp/blind_insertion_v2/ $D/blind_insertion_v2/; echo "c dreamin rc=$? $(date)"
echo "free after: $(free_gb) GB"
