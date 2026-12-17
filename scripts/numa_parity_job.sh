#!/usr/bin/env bash
# Builds run_tpch in NUMA placement configs and runs Typer (-e h) and/or
# Tectorwise (-e v) on this host, for the Typer/Tectorwise NUMA parity work
# (branch numa-typer-parity).
#
# Configs (CONFIGS, space separated):
#   base_spread    no NUMA option, threads spread round-robin over regions
#   base_packed    THREAD_PIN_PACKED
#   shard_spread   NUMA_SHARD
#   shard_packed   NUMA_SHARD + THREAD_PIN_PACKED
#   base_region    THREAD_PIN_REGION: one region's cores, then its SMT
#                  siblings, before the next region
# DEBUG=ON adds NUMA_DEBUG to every config (NUMA trace, placement checks;
# not for timing).
#
# Environment (defaults in brackets):
#   COMPILER  gcc | clang                                   [gcc]
#   CONFIGS   see above                                     [shard_spread]
#   ENGINES   h, v, h,v (one invocation each) or hv (both  [h]
#             engines in one invocation, as run_tpch runs)
#   QUERIES   run_tpch -q                                   [1,3,9,18]
#   THREADS   run_tpch -t, comma list; one invocation per
#             config and engine runs every count (NUMA_SHARD
#             re-shards per count without reloading)        [1]
#   SF        data /tank/alexb/swole/tpch/sf<SF>            [10]
#   REPS      run_tpch -r                                   [5]
#   SETTLE    run_tpch -s                                   [10]
#   DEBUG     ON | OFF                                      [OFF]
#   HUGE      ON | OFF, HUGE_2MB_MALLOC_HUGE                [ON]
#   TIMEOUT   seconds per run_tpch invocation               [3600]
#   LEAN      ON: lean-loading (LEAN_LOADING) for the shard
#             configs, which then copy only the columns the
#             QUERIES read; named <config>_lean              [OFF]
#   STALL     seconds without run_tpch stderr output before
#             it is stopped as hung; the unfinished counts
#             then run once more (e<engine>_resume.*)        [3600]
#   DIGEST    ON: one extra untimed run per query and thread
#             count, printing an order-independent result
#             digest (run_tpch env digest=1)                [OFF]
#   BEFORE    commit sha: also build and run every config from
#             that commit's source, configs suffixed _before []
#   GATES     comma list of NUMA_STEAL_GATE_US values for the
#             shard configs (not _before); "default" = the
#             compiled-in gate, others run as <config>_gate<v> [default]
#   REGISTER  1: register each build of this checkout in the
#             results database (register-build in CORPUS_BIN,
#             /tank/alexb/vldb-db/bin) so the run can be
#             ingested; 0: skip                             [1]
#
# Output: results/numa_parity_<host>_<stamp>/, laid out as flag_ablation.sh
# (one directory per compiler x config) so the bridge ingest reads it alike:
#   machine.txt               host, topology, memory, numa_balancing, git
#   <compiler>_<config>/build.log
#   <compiler>_<config>/build_event_id.txt, buildcmds.txt   registered build
#                             (as numa_<config>); none for _before and
#                             _gate<v> runs, which are not ingested
#   <compiler>_<config>/e<engine>.csv  run_tpch stdout (the profile CSV,
#                             one header per thread count)
#   <compiler>_<config>/e<engine>.err  run_tpch stderr (per-rep, [NT], ...)
#   timing.csv                config,engine,query,threads,rep,ms
#   nt.txt                    NUMA_DEBUG trace lines ([NT] ...), prefixed
#                             with config and engine
#   results.txt               result digests ([RESULT] ...), prefixed
#                             with config and engine
#   hugepages.csv             2 MB hugetlb pages per node and invocation:
#                             free before the run and the lowest free count
#                             sampled while it ran (used = before - min)
#   failures.txt              failed builds, run_tpch exits, and runs
#                             whose log has a "MAP_HUGETLB failed" line
#                             (malloc_huge / malloc_numa fell back to base
#                             pages); empty when everything ran cleanly
# Exits 1 only when no timing was recorded, so the bridge still copies the
# results of a partly failed job.
set -u -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH_HOST=${BENCH_HOST:-$(hostname -s 2>/dev/null || hostname)}
COMPILER=${COMPILER:-gcc}
CONFIGS=${CONFIGS:-shard_spread}
ENGINES=${ENGINES:-h}
QUERIES=${QUERIES:-1,3,9,18}
THREADS=${THREADS:-1}
SF=${SF:-10}
REPS=${REPS:-5}
SETTLE=${SETTLE:-10}
DEBUG=${DEBUG:-OFF}
HUGE=${HUGE:-ON}
TIMEOUT=${TIMEOUT:-3600}
DIGEST=${DIGEST:-OFF}
BEFORE=${BEFORE:-}
GATES=${GATES:-default}
REGISTER=${REGISTER:-1}
STALL=${STALL:-3600}
LEAN=${LEAN:-OFF}
TPCH_PATH=${TPCH_PATH:-/tank/alexb/swole/tpch/sf$SF}
case "$BENCH_HOST" in
  dubliner|roquefort|manchego|burrata|kafir|rpi5) MACHINE=$BENCH_HOST ;;
  *) MACHINE=custom ;;
esac

config_flags() {
  case "$1" in
    base_spread)  echo "" ;;
    base_packed)  echo "-DTHREAD_PIN_PACKED=ON" ;;
    shard_spread) echo "-DNUMA_SHARD=ON" ;;
    shard_packed) echo "-DNUMA_SHARD=ON -DTHREAD_PIN_PACKED=ON" ;;
    base_region)  echo "-DTHREAD_PIN_REGION=ON" ;;
    *) return 1 ;;
  esac
}
for c in $CONFIGS; do
  config_flags "$c" > /dev/null || { echo "unknown config $c" >&2; exit 2; }
done

OUT="$ROOT/results/numa_parity_${BENCH_HOST}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
{
  echo "host: $(hostname)  MACHINE: $MACHINE  COMPILER: $COMPILER"
  echo "date: $(date -Is)"
  echo "git:  $(git -C "$ROOT" rev-parse --short HEAD)"
  echo "CONFIGS: $CONFIGS  ENGINES: $ENGINES  QUERIES: $QUERIES  THREADS: $THREADS"
  echo "SF: $SF  REPS: $REPS  SETTLE: $SETTLE  DEBUG: $DEBUG  HUGE: $HUGE  DIGEST: $DIGEST  LEAN: $LEAN"
  echo "numa_balancing: $(cat /proc/sys/kernel/numa_balancing 2>/dev/null)"
  echo "BEFORE: ${BEFORE:-none}  GATES: $GATES"
  free -g | head -2 || true
  lscpu | grep -E 'Model name|^CPU\(s\)|Socket|NUMA node' || true
  grep -E 'HugePages_(Total|Free)' /proc/meminfo || true
} | tee "$OUT/machine.txt"

HP_FILES=(/sys/devices/system/node/node*/hugepages/hugepages-2048kB/free_hugepages)
# free 2 MB hugetlb pages per node, space separated (read builtin: no forks
# while sampling)
hp_free() {
  local f v out=()
  for f in "${HP_FILES[@]}"; do read -r v < "$f" && out+=("$v"); done
  echo "${out[*]}"
}
# hp_sample FILE: until killed, write the per-node minimum of hp_free to FILE
hp_sample() {
  local min cur i
  read -r -a min <<< "$(hp_free)"
  while :; do
    read -r -a cur <<< "$(hp_free)"
    for i in "${!cur[@]}"; do (( cur[i] < min[i] )) && min[i]=${cur[i]}; done
    # rename, so a reader never sees a truncated file when the sampler is
    # killed mid-write
    echo "${min[*]}" > "$1.tmp" && mv -f "$1.tmp" "$1"
    sleep 0.2
  done
}

echo "config,engine,query,threads,rep,ms" > "$OUT/timing.csv"
echo "config,engine,threads,node,free_before,free_min,used_max" > "$OUT/hugepages.csv"
: > "$OUT/nt.txt"
: > "$OUT/results.txt"
: > "$OUT/failures.txt"
fail() { echo "$*" | tee -a "$OUT/failures.txt" >&2; }
[ "$DIGEST" = ON ] && export digest=1

# register_build dir build_dir name cmake_args...: record run_tpch in the
# results database while the binary exists (as flag_ablation.sh); the bridge
# ingest only needs the build_event_id.txt it leaves in dir
register_build() {
  local d=$1 b=$2 name=$3; shift 3
  [ "$REGISTER" = 1 ] || return 0
  local reg=${CORPUS_BIN:-/tank/alexb/vldb-db/bin}/register-build cxx shim be
  if [ ! -f "$reg" ] || ! command -v python3 > /dev/null; then
    fail "$name not registered (no $reg or python3)"; return 0
  fi
  # register-build names the compiler from `c++ --version`: point c++ at the
  # compiler this build used, or clang builds are recorded as gcc
  cxx=$(sed -n 's/^set(CMAKE_CXX_COMPILER "\(.*\)")$/\1/p' "$b"/CMakeFiles/*/CMakeCXXCompiler.cmake 2> /dev/null | head -1)
  [ -n "$cxx" ] || { fail "$name not registered (compiler of $b unknown)"; return 0; }
  shim=$(mktemp -d)
  ln -s "$(command -v "$cxx" || echo "$cxx")" "$shim/c++"
  { echo "cmake $*"
    echo "commit: $(git -C "$ROOT" rev-parse HEAD)"
    echo "built: $(date -Is) on $(hostname -s)"; } > "$d/buildcmds.txt"
  if be=$(PATH="$shim:$PATH" CORPUS_SCRATCH=${SLURM_TMPDIR:-/tmp} python3 "$reg" \
        --binary "$b/run_tpch" --buildcmds "$d/buildcmds.txt" --config "$name" \
        --repo "$ROOT" 2> "$d/register.err") && [[ $be =~ ^[0-9]+$ ]]; then
    echo "$be" > "$d/build_event_id.txt"
    echo "$name registered: build_event $be"
  else
    fail "$name registration failed (see $(basename "$d")/register.err)"
  fi
  rm -rf "$shim"
}

# run_watched counts prefix: run_tpch -t counts into prefix.csv / prefix.err;
# killed after TIMEOUT, or after STALL seconds without stderr output (a hung
# query). Sets rc (124: timeout, 125: stalled).
run_watched() {
  timeout "$TIMEOUT" "$B/run_tpch" -p "$TPCH_PATH/" "${eflag[@]}" \
    -q "$QUERIES" -t "$1" -r "$REPS" -s "$SETTLE" > "$2.csv" 2> "$2.err" &
  local pid=$! size=-1 s quiet=0 stalled=0
  while kill -0 "$pid" 2> /dev/null; do
    sleep 5
    s=$(stat -c %s "$2.err" 2> /dev/null || echo 0)
    if [ "$s" != "$size" ]; then size=$s quiet=0; else quiet=$((quiet + 5)); fi
    if [ "$quiet" -ge "$STALL" ]; then
      echo "   no output for ${STALL}s: stopping run_tpch"
      stalled=1; kill "$pid" 2> /dev/null; break
    fi
  done
  wait "$pid"; rc=$?
  [ "$stalled" = 1 ] && rc=125
  return 0
}

# Sources: the checked-out commit, and with BEFORE=<sha> that commit's source
# too (git archive, simde copied from this checkout), built and run with the
# same harness; its configs get the suffix _before.
SOURCES="after"
if [ -n "$BEFORE" ]; then
  SRC_BEFORE="$ROOT/build_flags/$BENCH_HOST/src_$BEFORE"
  if [ ! -f "$SRC_BEFORE/CMakeLists.txt" ]; then
    rm -rf "$SRC_BEFORE" && mkdir -p "$SRC_BEFORE" &&
      git -C "$ROOT" archive "$BEFORE" | tar -x -C "$SRC_BEFORE" &&
      cp -a "$ROOT/3rdparty/simde/." "$SRC_BEFORE/3rdparty/simde/" ||
      { echo "cannot export $BEFORE" >&2; exit 1; }
  fi
  # the hugetlb fallback warning (Memory.hpp) in the reference build too;
  # Memory.hpp is otherwise unchanged since 98f4a54
  cp "$ROOT/include/common/runtime/Memory.hpp" "$SRC_BEFORE/include/common/runtime/Memory.hpp"
  echo "BEFORE source: Memory.hpp from $(git -C "$ROOT" rev-parse --short HEAD)" >> "$OUT/machine.txt"
  SOURCES="after before"
fi

for src in $SOURCES; do
for c in $CONFIGS; do
  if [ "$src" = before ]; then
    S="$SRC_BEFORE"; name="${c}_before"; tag="_ref$BEFORE"
  else
    S="$ROOT"; name="$c"; tag=""
  fi
  # lean-loading only changes what NUMA_SHARD copies
  lean=""; [ "$LEAN" = ON ] && [ "${c#shard}" != "$c" ] && lean=_lean
  name="$name$lean"
  B="$ROOT/build_flags/$BENCH_HOST/numa_${COMPILER}_${c}${lean}_dbg${DEBUG}_huge${HUGE}$tag"
  D="$OUT/${COMPILER}_$name"
  mkdir -p "$D"
  # shellcheck disable=SC2207
  cmake_args=(-S "$S" -B "$B" -DCMAKE_BUILD_TYPE=Release
    -DCOMPILER="$COMPILER" -DTARGET_MACHINE="$MACHINE"
    -DNUMA_DEBUG="$DEBUG" -DHUGE_2MB_MALLOC_HUGE="$HUGE" $(config_flags "$c")
    $([ -n "$lean" ] && echo -DLEAN_LOADING=ON))
  # Configured twice: CMakeLists.txt rebuilds CMAKE_CXX_FLAGS_RELEASE from
  # itself, so the first configure of a build dir drops -DNDEBUG.
  if ! { cmake "${cmake_args[@]}" > "$D/build.log" 2>&1 &&
         cmake "$B" >> "$D/build.log" 2>&1 &&
         cmake --build "$B" -j "$(nproc)" --target run_tpch \
           >> "$D/build.log" 2>&1; }; then
    fail "build $name failed (see ${COMPILER}_$name/build.log)"
    tail -30 "$D/build.log" >&2
    continue
  fi
  grep -qs -- -DNDEBUG "$B/CMakeFiles/tpch.dir/flags.make" "$B/build.ninja" &&
    echo "$name: NDEBUG" >> "$OUT/machine.txt" ||
    echo "$name: asserts ON (no -DNDEBUG)" | tee -a "$OUT/machine.txt" >&2
  # database config name: numa_<config>, plus what differs from HUGE=ON,
  # DEBUG=OFF; _before sources are a git archive and are not registered
  if [ "$src" = after ]; then
    reg_name="numa_$c$lean$([ "$HUGE" = ON ] || echo _nohuge)$([ "$DEBUG" = OFF ] || echo _debug)"
    register_build "$D" "$B" "$reg_name" "${cmake_args[@]}"
  fi
  # GATES: steal-gate values (NUMA_STEAL_GATE_US) for the shard configs of
  # this checkout; "default" leaves the compiled-in gate, any other value
  # adds a run named <config>_gate<value> (its own directory, no build id)
  gates=default
  [ "$src" = after ] && [ "${c#shard}" != "$c" ] && gates=$GATES
  for g in ${gates//,/ }; do
  if [ "$g" = default ]; then
    rname=$name; unset NUMA_STEAL_GATE_US
  else
    rname=${name}_gate$g; export NUMA_STEAL_GATE_US=$g
  fi
  RD="$OUT/${COMPILER}_$rname"; mkdir -p "$RD"
  for e in ${ENGINES//,/ }; do
  # hv: both engines in one invocation (no -e; Tectorwise runs first)
  eflag=(-e "$e"); [ "$e" = hv ] && eflag=()
  # one invocation for all thread counts: the data is loaded once, and with
  # NUMA_SHARD run_tpch re-shards over the regions each count occupies. If it
  # fails or stalls, the counts it did not finish run once more, in
  # e<engine>_resume.*, after the unfinished count's rows are dropped
  echo "== $rname -e $e -t $THREADS"
  hp_before=$(hp_free)
  hp_min="$OUT/.hp_min"; echo "$hp_before" > "$hp_min"
  hp_sample "$hp_min" & hp_pid=$!
  counts=$THREADS; log="$RD/e$e"; attempt=1
  while :; do
    run_watched "$counts" "$log"
    cut=0 # stderr lines from here on belong to the unfinished count
    if [ $rc -ne 0 ]; then
      fail "run_tpch $rname -e $e -t $counts exited $rc (see ${COMPILER}_$rname/$(basename "$log").err)"
      last=$(sed -n 's/^--- threads: \([0-9]*\) ---$/\1/p' "$log.err" | tail -1)
      remaining=$counts
      if [ -n "$last" ]; then
        cut=$(grep -n "^--- threads: $last ---\$" "$log.err" | tail -1 | cut -d: -f1)
        remaining=$(tr , '\n' <<< "$counts" | sed -n "/^$last\$/,\$p" | paste -sd,)
        # stdout has one header per count that printed a row: drop the
        # unfinished count's header and rows, if it got that far
        nh=$(grep -c -E '^ *name *,' "$log.csv")
        if [ "$nh" -ge "$(grep -c '^--- threads: ' "$log.err")" ]; then
          hl=$(grep -n -E '^ *name *,' "$log.csv" | tail -1 | cut -d: -f1)
          head -n $((hl - 1)) "$log.csv" > "$log.csv.tmp" && mv "$log.csv.tmp" "$log.csv"
        fi
      fi
    fi
    errpart() { if [ "$cut" -gt 0 ]; then head -n $((cut - 1)) "$log.err"; else cat "$log.err"; fi; }
    hl=$(grep -h -m1 "MAP_HUGETLB failed" "$log.err" "$log.csv") &&
      fail "run_tpch $rname -e $e fell back to base pages: $hl"
    # "per-rep q18 h t88 : 12.3 45.6 ..." (engine from the label)
    errpart | awk -v c="$rname" '/^per-rep /{
        split($0, a, ":"); h = a[1]; sub(/^per-rep /, "", h)
        n = split(h, f, " "); q = f[1]; e = f[2]; t = f[n]; sub(/^t/, "", t)
        m = split(a[2], ms, " ")
        for (i = 1; i <= m; i++) printf "%s,%s,%s,%s,%d,%s\n", c, e, q, t, i, ms[i]
      }' >> "$OUT/timing.csv"
    errpart | grep '^\[NT\]' | sed "s/^/$rname e=$e /" >> "$OUT/nt.txt"
    errpart | grep '^\[RESULT\]' | sed "s/^/$rname e=$e /" >> "$OUT/results.txt"
    { [ $rc -eq 0 ] || [ $attempt -ge 2 ]; } && break
    attempt=2; counts=$remaining; log="$RD/e${e}_resume"
    echo "   resuming -t $counts"
  done
  kill "$hp_pid" 2> /dev/null; wait "$hp_pid" 2> /dev/null
  read -r -a hb <<< "$hp_before"; read -r -a hm < "$hp_min"
  for i in "${!hb[@]}"; do hm[i]=${hm[i]:-${hb[i]}}; done
  for i in "${!hb[@]}"; do
    echo "$rname,$e,all,$i,${hb[i]},${hm[i]},$((hb[i] - hm[i]))" >> "$OUT/hugepages.csv"
  done
  echo "   hugepages used per node: $(for i in "${!hb[@]}"; do printf '%s ' $((hb[i] - hm[i])); done)"
  done
  done
done
done
unset NUMA_STEAL_GATE_US
echo "$(($(wc -l < "$OUT/timing.csv") - 1)) timings, $(wc -l < "$OUT/nt.txt") trace lines, $(wc -l < "$OUT/results.txt") digests in $OUT"
[ -s "$OUT/failures.txt" ] && echo "$(wc -l < "$OUT/failures.txt") failures, see failures.txt" >&2
[ "$(wc -l < "$OUT/timing.csv")" -gt 1 ]
