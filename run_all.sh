#!/usr/bin/env bash
# Project A analysis pipeline. Run from this folder:  bash run_all.sh [st|lsa]
# Inputs are in ./data (see README.md); everything is written to ./out
set -euo pipefail
EMB="${1:-st}"
PY="${PYTHON:-$(command -v python3 || command -v python)}"
mkdir -p out
"$PY" 01_questionnaires_clean_score.py data out
"$PY" 02_questionnaires_models.py out
"$PY" 03_questionnaires_figure.py out
"$PY" 04_sessions_parse.py data/sessions out/sess_utterances.csv
"$PY" 05_sessions_speaker_map.py out/sess_utterances.csv out/participant_key.csv out
"$PY" 06_sessions_trajectories.py --utterances out/session_utterances_mapped.csv --out out --embedder "$EMB"
"$PY" 07_sessions_figure.py out
"$PY" 08_feedback_gaps.py data/feedback_trackA out
echo "Done. Outputs are in ./out"
