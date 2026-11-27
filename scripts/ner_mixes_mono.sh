# Source on Hypatia AFTER ner_sets.sh and ner_mixes.sh: RenNER v2.2, MIX_SFULL_LC25 reduced to one language (scripts/ner3_mono_build.py). Same set names as the
# full mix; sets that are empty for a language are left out. modern_silver: the seed-1 sample of the original file, reduced to the language, read without a cap.
# DEV_<MIX>: early-stopping dev of the language, read per run by scripts/ner3_seeds_train_task.sh.
export MD="$ND/train_mono/data"
for _l in la es it fr; do
  _u=$(echo "$_l" | tr a-z A-Z)
  _m="--train ours=$MD/ours_$_l.jsonl --train hist_gold=$MD/hist_gold_$_l.jsonl --train modern_silver=$MD/modern_${_l}_s1.jsonl"
  case "$_l" in
    la) _m="$_m --train silver_bal_la=$SIL/silver_balanced_la.jsonl" ;;
    es|it) _m="$_m --train silver_bal_$_l=$SIL/silver_balanced_$_l.jsonl --train silver_res_$_l=$SIL/silver_reserve_$_l.jsonl" ;;
  esac
  export MIX_MONO_$_u="$_m --train aug_lc=$MD/aug_$_l.jsonl"
  export DEV_MIX_MONO_$_u="$MD/dev_$_l.jsonl"
done
unset _l _u _m
