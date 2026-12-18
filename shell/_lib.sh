#!/usr/bin/env bash
# 公共函数：被 shell/tier*.sh source。
#
# 约定：
# - 每个 tier 脚本在顶部设置 LOG_DIR、FORCE、SLEEP_AFTER_STAGE 后调用这里的函数；
# - run_stage 用于串行/单任务命令；run_bg + wait_all 用于 2 张 GPU 并行的训练任务；
# - 所有命令都用 nohup 启动并把 stdout/stderr 写到 $LOG_DIR/<name>.out；
# - 哨兵文件存在且 FORCE!=1 时跳过该步，便于断点续跑。

LOG_DIR="${LOG_DIR:-outputs/logs}"
FORCE="${FORCE:-0}"
SLEEP_AFTER_STAGE="${SLEEP_AFTER_STAGE:-10}"

mkdir -p "$LOG_DIR"

_timestamp() { date '+%F %T'; }
_log() { echo "[$(_timestamp)] $*"; }

# 串行执行一个命令；失败返回非零。
# 用法：run_stage <name> <sentinel-file> <command...>
run_stage() {
  local name="$1" sentinel="$2"
  shift 2
  if [ "$FORCE" != "1" ] && [ -n "$sentinel" ] && [ -e "$sentinel" ]; then
    _log "SKIP  $name  (found $sentinel)"
    return 0
  fi
  local log="$LOG_DIR/${name}.out"
  _log "START $name"
  nohup "$@" > "$log" 2>&1 &
  local pid=$!
  wait "$pid"
  local rc=$?
  if [ $rc -ne 0 ]; then
    _log "FAIL  $name (exit $rc) — see $log"
    return $rc
  fi
  _log "DONE  $name"
  sleep "$SLEEP_AFTER_STAGE"
  return 0
}

# 并行队列：run_bg <name> <sentinel-file> <gpu> <command...>
PIDS=()
run_bg() {
  local name="$1" sentinel="$2" gpu="$3"
  shift 3
  if [ "$FORCE" != "1" ] && [ -n "$sentinel" ] && [ -e "$sentinel" ]; then
    _log "SKIP  $name  (found $sentinel)"
    return 0
  fi
  local log="$LOG_DIR/${name}.out"
  _log "START $name (gpu=$gpu)"
  CUDA_VISIBLE_DEVICES="$gpu" nohup "$@" > "$log" 2>&1 &
  PIDS+=("$!|$name")
}

# 等待 run_bg 启动的全部任务；任一失败返回非零。之后停留 SLEEP_AFTER_STAGE 秒。
wait_all() {
  local rc=0
  local item pid name
  if [ "${#PIDS[@]}" -eq 0 ]; then
    sleep "$SLEEP_AFTER_STAGE"
    return 0
  fi
  for item in "${PIDS[@]}"; do
    pid="${item%%|*}"
    name="${item#*|}"
    if wait "$pid"; then
      _log "DONE  $name"
    else
      _log "FAIL  $name — see $LOG_DIR/${name}.out"
      rc=1
    fi
  done
  PIDS=()
  sleep "$SLEEP_AFTER_STAGE"
  return $rc
}

# 目录里是否已有匹配文件（用于基线脚本的哨兵判断）
# 用法：has_glob <pattern>
has_glob() {
  compgen -G "$1" > /dev/null 2>&1
}
