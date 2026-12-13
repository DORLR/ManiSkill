#!/bin/bash
# HANDOFF 38.3 verification: size + sha256 of every backed-up file, container vs rs2; writes MANIFEST_sha256_<part>.txt
# (container-side list) and VERIFY_<part>.txt (diff result) into the backup folder. usage: verify38.sh bl_runs|bi2_v31|blind_insertion_v2|top
set -u -o pipefail
part=$1; D=/mnt/storage3/qingxin/dreamin_v2_container_backup_2026-12-13; H=root@connect.weste.seetacloud.com
S="ssh -i /mnt/storage2/qingxin/keys/autodl_weste -o IdentitiesOnly=yes -o UserKnownHostsFile=/mnt/storage2/qingxin/keys/known_hosts -p 51516 -o ServerAliveInterval=30"
case $part in
  bl_runs) src=/root/autodl-tmp/bl_runs; ex='-path ./main31/dv3_s0/replay -prune -o -name resume -type d -prune -o' ;;
  top) src=/root/autodl-tmp; ex='-mindepth 1 -maxdepth 1 ! -name JOBS.md ! -name dreamin_reference\*.csv -prune -o' ;;
  *) src=/root/autodl-tmp/$part; ex='' ;;
esac
$S $H "cd $src && find . $ex -type f -printf '%s %p\n' | sort -k2 > /tmp/m38_size.txt && cut -d' ' -f2- /tmp/m38_size.txt | tr '\n' '\0' | xargs -0 -r sha256sum | sort -k2 > /tmp/m38_sha.txt; wc -l < /tmp/m38_sha.txt" > /dev/null
$S $H "cat /tmp/m38_size.txt" > $D/MANIFEST_size_$part.txt; $S $H "cat /tmp/m38_sha.txt" > $D/MANIFEST_sha256_$part.txt
cd $D/$part && sha256sum -c --quiet $D/MANIFEST_sha256_$part.txt > $D/VERIFY_$part.txt 2>&1; rc=$?
bad=0; while read -r sz p; do [[ $(stat -c %s "$p" 2>/dev/null) == "$sz" ]] || { echo "SIZE MISMATCH $p" >> $D/VERIFY_$part.txt; bad=$((bad+1)); }; done < $D/MANIFEST_size_$part.txt
n=$(wc -l < $D/MANIFEST_sha256_$part.txt); b=$(awk '{s+=$1} END {print s}' $D/MANIFEST_size_$part.txt)
echo "$part: files $n bytes $b sha256 rc=$rc size_mismatches=$bad $(date)" | tee -a $D/VERIFY_summary.txt
