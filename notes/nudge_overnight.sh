#!/bin/bash
# Overnight nudge for the agent in tmux session qingxin-piper (Qingxin, 2026-12-16). Ends by itself after 9 hours.
for i in $(seq 1 18); do
  sleep 1800
  tmux has-session -t qingxin-piper 2>/dev/null || exit 0
  if ! tmux capture-pane -pt qingxin-piper -S -6 | grep -q "esc to interrupt"; then
    tmux send-keys -t qingxin-piper "Automatic nudge $i (user offline): continue the overnight plan of HANDOFF 17-Z and 17-AA. Check every run, fix anything broken, start whatever is next in the priority list, update STATUS.md and the table at the top of notes/REPORT_s17.md. Do not ask."
    sleep 1; tmux send-keys -t qingxin-piper Enter
    echo "$(TZ=America/Toronto date +%H:%M) nudged $i" >> /mnt/storage3/qingxin/dreamin_piper/notes/nudge_overnight.log
  else
    echo "$(TZ=America/Toronto date +%H:%M) busy, no nudge $i" >> /mnt/storage3/qingxin/dreamin_piper/notes/nudge_overnight.log
  fi
done
