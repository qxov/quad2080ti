#!/bin/bash
# GATED: требует окна - run only inside an orchestrator-declared window, with other inference paused.
#
# ab_load_pipe.sh - the GPU half of the Q20c claim: FNX_LOAD_PIPE (page-locked Stager group buffers, a routed
# expert's bytes DMA'd straight into their pool slot) shortens the place phase of the model load WITHOUT moving a
# weight byte. The CPU half (probes/q20c) says the bytes and the addresses are the same; this window says what that
# is worth in seconds, and pins the weights on the live card.
#
#   base  the canonical prod exe (DEPTH-WT/build-pfpeer, md5 d3f0be9ae28147c1ee9e937c2b6ce4c2): the place chain prod
#         runs today - gather a card's slice of every expert into a host temp, upload it to a layer-sized VRAM temp,
#         copy it again device-to-device into the pool slot
#   pipe  /tmp/fx/strata-split-4-load with FNX_LOAD_PIPE=1: the page-locked chain
#   off   the same exe with FNX_LOAD_PIPE=0: only this branch's flagless part is measured (the Q8_0 split before the
#         first upload). If pipe beats off and off beats base, both parts are real; if off == base, the flagless part
#         is noise and the whole effect belongs to the switch.
#
# What an arm measures is its own engine log's load lines (WL_GREP keeps them in <tag>_extra.txt):
#   fnx: weights read in <r> s of reading (...), placed in <p> s   <- <p> is the half this change targets
#   sfnx: loaded in <t> s                                         <- the load the harness reports
#   fnx: FNX_LOAD_PIPE on: <N> of 192 card-layers ...             <- did the chain run? 156 for this file
# and the first token's full-vocabulary float32 logits of every probe request (logits_pin.sh): the weight-identity
# claim, row for row, not a text md5. A moved byte between two expert slots shows up there.
#
# Run detached, then read the driver log (a foreground ssh call may not span the restarts):
#   ssh dickpic 'setsid nohup env RUN=1 PASSES=1 bash \
#     /home/akuksov/projects/quad2080ti/tirex999/EXP-LOAD-WT/probes/q20c/ab_load_pipe.sh \
#     > /tmp/fx/expload/ab_load_pipe_$(date +%Y%m%d_%H%M%S).driver.log 2>&1 &'
#
# knobs: PASSES (whole base,pipe,off sequences, default 1 - a load arm is a full prod restart, about 4 min each),
# REPEATS (probe requests per arm, default from window_lib), KEEP_ARM, HEALTH_S.
set -u
SCRIPT_NAME=ab_load_pipe
R=/home/akuksov/projects/quad2080ti/tirex999
CANON=$R/SHIP-ALL/arm-base/src/split/strata-split-4
CANON_MD5=05531811fbf1e917cf8429353e838458  # the live ship-all prod exe, re-pinned 2026-12-15
PIPE=$R/WT-Q8SPLIT/build/src/split/strata-split-4
PIPE_MD5=361052664d7e7dc99c53fd18635c9899
OUT=/tmp/fx/expload/ab_load_pipe_$(date +%Y%m%d_%H%M%S)
: "${PASSES:=1}"

# the window machinery (prod snapshot/restore, pre-flight, health waits) and the logits pin live with the
# decode experiments; reuse them rather than inventing a second safety model
. "$R/EXP-DQ-WT/scripts/exp/window_lib.sh"
export LOGITSPIN="$R/EXP-DQ-WT/scripts/exp/logits_pin.sh"   # exported: WL_POST_ARM runs in a child shell

md5of() { [ -f "$1" ] && md5sum "$1" | cut -d' ' -f1 || echo MISSING; }

if [ "${RUN:-0}" != "1" ]; then
    echo "$SCRIPT_NAME: DRY RUN (no RUN=1) - would run these arms (touching nothing):"
    echo "  base  $CANON  md5 $(md5of "$CANON")   (must be $CANON_MD5)"
    echo "  pipe  $PIPE   md5 $(md5of "$PIPE")    (must be $PIPE_MD5) + FNX_LOAD_PIPE=1"
    echo "  off   $PIPE   md5 $(md5of "$PIPE")    + FNX_LOAD_PIPE=0"
    echo "  PASSES=$PASSES REPEATS=$REPEATS KEEP_ARM=$KEEP_ARM  out would be: $OUT"
    echo "  every arm: --set FNX_DUMP_FIRST_LOGITS=\$OUT/<tag>.logits, then $LOGITSPIN"
    exit 0
fi

[ "$(md5of "$CANON")" = "$CANON_MD5" ] \
    || { echo "$SCRIPT_NAME: refusing: prod exe md5 is not $CANON_MD5 - re-verify the canonical exe first"; exit 2; }
[ -x "$PIPE" ] || { echo "$SCRIPT_NAME: refusing: no $PIPE"; exit 2; }
[ "$(md5of "$PIPE")" = "$PIPE_MD5" ] \
    || echo "$SCRIPT_NAME: note: $PIPE md5 is $(md5of "$PIPE"), not $PIPE_MD5 - rebuilt since this script was written"
[ -r "$LOGITSPIN" ] || { echo "$SCRIPT_NAME: refusing: no logits pin at $LOGITSPIN"; exit 2; }
echo "$SCRIPT_NAME: $(date '+%T') out=$OUT  canon $(md5of "$CANON")  arm $(md5of "$PIPE")"

export CANON_MD5
export TEXTPIN="$R/EXP-DQ-WT/scripts/exp/text_pin.sh"
export WL_POST_ARM='bash $TEXTPIN; bash $LOGITSPIN'
export WL_GREP='sfnx: loaded in|fnx: weights read in|FNX_LOAD_PIPE|\[DEBUG-FNX\]'

tags=(base pipe off)
declare -A exe_of note_of extra_of
exe_of[base]=$CANON; note_of[base]="the place chain prod runs today"
exe_of[pipe]=$PIPE;  note_of[pipe]="page-locked group buffers, experts DMA'd to their slots"
exe_of[off]=$PIPE;   note_of[off]="same build, switch off: only the flagless Q8_0 split"
extra_of[base]='--set FNX_DUMP_FIRST_LOGITS=__DUMP__'
extra_of[pipe]='--set FNX_LOAD_PIPE=1 --set FNX_DUMP_FIRST_LOGITS=__DUMP__'
extra_of[off]='--set FNX_LOAD_PIPE=0 --set FNX_DUMP_FIRST_LOGITS=__DUMP__'

wl_open
fail=0
for p in $(seq 1 "$PASSES"); do
    for t in "${tags[@]}"; do
        tag=$t; [ "$PASSES" -gt 1 ] && tag="${t}_p${p}"
        dump="$OUT/$tag.logits"
        read -r -a argarr <<< "${extra_of[$t]//__DUMP__/$dump}"
        wl_arm "$tag" "${exe_of[$t]}" "${note_of[$t]}" ${argarr[@]+"${argarr[@]}"} || { fail=1; break; }
    done
    [ "$fail" = 0 ] || break
done

wl_close || fail=1

# ---- the load table: every arm's own lines about its own load
printf 'tag\tread s\tplace s\tloaded s\thost_pinned GiB\tpipe line\n' > "$OUT/load.tsv"
for f in "$OUT"/*.logpath; do
    [ -r "$f" ] || continue
    tag=$(basename "$f" .logpath)
    el=$(cat "$f")
    [ -r "$el" ] || { echo "$SCRIPT_NAME: $tag: engine log unread: $el"; continue; }
    line=$(grep -a 'weights read in' "$el" | tail -1)
    read_s=$(printf '%s\n' "$line" | sed -n 's/.*weights read in \([0-9.]*\) s.*/\1/p')
    place_s=$(printf '%s\n' "$line" | sed -n 's/.*placed in \([0-9.]*\) s.*/\1/p')
    total_s=$(grep -a 'sfnx: loaded in' "$el" | tail -1 | sed -n 's/.*loaded in \([0-9.]*\) s.*/\1/p')
    pinned=$(grep -a 'host_pinned=' "$el" | tail -1 | sed -n 's/.*host_pinned=\([0-9.]*\) GiB.*/\1/p')
    pl=$(grep -a 'FNX_LOAD_PIPE on:' "$el" | tail -1 | cut -c1-64)
    [ -n "$pl" ] || pl='(no line: the old chain ran)'
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$tag" "${read_s:-?}" "${place_s:-?}" "${total_s:-?}" "${pinned:-?}" "$pl" >> "$OUT/load.tsv"
done
echo
echo "======== load lines (each arm's own engine log) ========"
column -t -s $'\t' "$OUT/load.tsv"

# ---- the weight-identity verdict: the first token's whole logits row, per arm
echo
if [ -r "$OUT/logitsmd5.tsv" ]; then
    echo "======== logits pin (first-token rows, float32, full vocabulary) ========"
    column -t -s $'\t' "$OUT/logitsmd5.tsv"
    same=$(cut -f2 "$OUT/logitsmd5.tsv" | sort -u | wc -l)
    echo "identity: $(wc -l < "$OUT/logitsmd5.tsv") arms, $same distinct combined md5 $([ "$same" = 1 ] && echo '- every arm read the same weights' || echo '- LOOK: the arms do NOT agree byte for byte')"
else
    echo "identity: NO PIN - logits_pin.sh produced nothing; the bit-identity claim stays UNCHECKED"
    fail=1
fi

echo "======== $(date '+%T') $SCRIPT_NAME: DONE out=$OUT fail=$fail ========"
[ "$fail" = 0 ] || exit 1
