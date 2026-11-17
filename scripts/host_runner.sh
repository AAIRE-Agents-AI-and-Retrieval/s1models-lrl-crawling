# One runner pass on a host, under nice 19 with the host guard (scripts/host_guard.py).
# Usage (from ~/lrl-crawl-e68/repo): bash scripts/host_runner.sh NAME PARALLEL RUNS_DIR -- <run_many.py run args>
# Give each ZSL seed its own RUNS_DIR: the runner names logs and state events by (arm, label), not by tag.
# Uses the main runs venv and the final zero-shot model model of ~/lrl-crawl-e39 (read only); env LRL_PY, LRL_ZS_MODEL_DIR,
# LRL_HOST_DATA, LRL_GLOTLID_MODEL change these paths. Logs: RUNS_DIR/NAME.{log,guard.log}.
set -eu
NAME=$1; PAR=$2; RUNS=$3; shift 4
mkdir -p "$RUNS"
# Paths from env vars; the defaults are the host layout of the rule runs.
HOST_DATA=${LRL_HOST_DATA:-$HOME/lrl-crawl-data}
export LRL_GLOTLID_MODEL=${LRL_GLOTLID_MODEL:-$HOST_DATA/models/model_v3.bin}
PY=${LRL_PY:-$HOME/lrl-crawl-e39/venv/bin/python}
ZS_DIR=${LRL_ZS_MODEL_DIR:-$HOME/lrl-crawl-e39/models/e54}
nohup nice -n 19 $PY scripts/run_many.py run --runs-dir "$RUNS" --python $PY \
  --zs-model-dir "$ZS_DIR" --zs-model-name zs_final \
  --jev-mode dry --parallel "$PAR" --max-rss-gb 4.5 --min-free-gb 20 --max-disk-gb 20 "$@" \
  > "$RUNS/$NAME.log" 2>&1 &
RPID=$!
nohup nice -n 19 $PY scripts/host_guard.py --pid $RPID --log "$RUNS/$NAME.guard.log" \
  --min-avail-gb 4 --max-tree-rss-gb $(( PAR * 5 )) --min-free-gb 20 > /dev/null 2>&1 &
echo "runner pid $RPID guard pid $!"
