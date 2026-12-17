#!/usr/bin/env bash
# Commit one data folder and push, retrying when another job pushed first.
set -u
path="$1"; msg="$2"
git config user.name "tennis-bot"
git config user.email "tennis-bot@users.noreply.github.com"
git add $path
git commit -qm "data: $msg $(date -u +%FT%TZ)" || { echo "nothing to commit"; exit 0; }
for i in 1 2 3 4 5 6; do
  git pull -q --rebase && git push -q && exit 0
  sleep $((5 + RANDOM % 25))
done
exit 1
