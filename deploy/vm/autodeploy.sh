#!/usr/bin/env bash
# Pull-based continuous deployment (cron, every 2 minutes).
# A new commit on master is deployed ONLY if its GitHub Actions `deploy` job succeeded, and that job
# runs only after unit tests, data validation and the model evaluation gate all passed.
set -uo pipefail
R=${REPO_DIR:-/opt/selfheal-mlops}
cd "$R" || exit 1
exec 9>/tmp/selfheal-autodeploy.lock; flock -n 9 || exit 0
git fetch -q origin || exit 0
LATEST=$(git rev-parse origin/master); CURRENT=$(git rev-parse HEAD)
[ "$LATEST" = "$CURRENT" ] && exit 0
GH_REPO=$(git remote get-url origin | sed -E 's#.*github.com[:/]([^/]+/[^/.]+)(\.git)?$#\1#')
GATE=$(curl -fsS "https://api.github.com/repos/$GH_REPO/commits/$LATEST/check-runs?check_name=deploy" \
       | jq -r '.check_runs[0].conclusion // "pending"')
echo "$(date -Is) new commit ${LATEST:0:7} on master - release gate: $GATE"
if [ "$GATE" = "success" ]; then
  bash "$R/deploy/vm/deploy.sh" "$LATEST"
else
  echo "$(date -Is) not deploying ${LATEST:0:7}; production stays on ${CURRENT:0:7}"
fi
