#!/bin/bash
# Build the baseline Python envs on an Alliance cluster (Fir / Trillium): python module + venv with EXACTLY the
# package versions of the AutoDL container (pip freeze of each container env: <name>_freeze.txt in this folder).
# Alliance pip refuses manylinux wheels: during pip only, a patched _manylinux.py (always compatible) is put on
# PYTHONPATH and the Alliance wheelhouse config is disabled (PyPI index; pytorch cu128 and jax cuda indexes added).
# Usage: install_envs_alliance.sh ENVS_DIR REPO_ROOT [name ...]   (names: wmins dv3 tdmpc2 rlpd wsrl; default all)
set -uo pipefail
E=$1; ROOT=$2; shift 2
WHICH=${*:-wmins dv3 tdmpc2 rlpd wsrl}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
set +u  # /etc/profile and Lmod read unset variables
type module >/dev/null 2>&1 || source /etc/profile
type module >/dev/null 2>&1 || { echo "FAIL: no 'module' command"; exit 1; }
mkdir -p "$E/pipfix"
cat > "$E/pipfix/_manylinux.py" <<'PY'
manylinux1_compatible = True
manylinux2010_compatible = True
manylinux2014_compatible = True
def manylinux_compatible(*_, **__):
    return True
PY
module load StdEnv/2023 || { echo "FAIL: module load StdEnv/2023"; exit 1; }
set -u
declare -A PYV=([wmins]=3.10 [dv3]=3.10 [tdmpc2]=3.11 [rlpd]=3.10 [wsrl]=3.10)
NFAIL=0
for w in $WHICH; do
  echo "=== $w $(date +%T)"
  v=${PYV[$w]:-}; fz="$HERE/${w}_freeze.txt"
  if [[ -z "$v" || ! -f "$fz" ]]; then echo "$w FAIL: unknown env or missing $fz"; NFAIL=$((NFAIL+1)); continue; fi
  if ! (set +u; module load python/$v && { [ -x "$E/$w/bin/python" ] || python -m venv "$E/$w"; }); then
    echo "$w FAIL: venv"; NFAIL=$((NFAIL+1)); continue; fi
  "$E/$w/bin/python" -c "import sys; assert sys.version.startswith('$v.'), sys.version" || { echo "$w FAIL: python version"; NFAIL=$((NFAIL+1)); continue; }
  grep -v "^-e \|^mani_skill\|^#" "$fz" > "$E/${w}_req.txt"
  PIPX="env PYTHONPATH=$E/pipfix PIP_CONFIG_FILE=/dev/null $E/$w/bin/pip install --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cu128 -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html"
  ok=1
  $PIPX --upgrade "pip<25" || ok=0
  [[ $ok == 1 ]] && { $PIPX --no-deps -r "$E/${w}_req.txt" || ok=0; }
  if [[ $ok == 1 ]] && grep -q "^-e .*mani_skill" "$fz"; then $PIPX --no-deps -e "$ROOT/third_party/ManiSkill" || ok=0; fi
  # report: exact match against the container freeze (except the editable ManiSkill line)
  diff <(grep -v "^-e \|^mani_skill\|^#" "$fz" | sort) <("$E/$w/bin/pip" freeze 2>/dev/null | grep -v "^-e \|^mani_skill\|^#" | sed 's#^jaxlib @ .*jaxlib-\([^-]*\)-.*#jaxlib==\1#; s#%2B#+#' | sort) > "$E/${w}_freeze_diff.txt" || ok=0
  if [[ $ok == 1 && $w == rlpd ]]; then cp "$HERE/rlpd_sitecustomize.py" "$("$E/$w/bin/python" -c 'import site; print(site.getsitepackages()[0])')/sitecustomize.py" || ok=0; fi
  if [[ $ok == 1 && -f "$HERE/${w}_check.py" ]]; then "$E/$w/bin/python" "$HERE/${w}_check.py" || ok=0; fi
  echo "$w ok=$ok (freeze diff lines: $(wc -l < "$E/${w}_freeze_diff.txt")) $(date +%T)"
  [[ $ok == 1 ]] || NFAIL=$((NFAIL+1))
done
echo "done NFAIL=$NFAIL $(date +%T)"
