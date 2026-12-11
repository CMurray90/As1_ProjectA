# Project A analysis pipeline

Python scripts for the Project A manuscript (transdisciplinary co-framing with LLM feedback). Data frozen 11/28/26.

## Quick start

```bash
pip install -r requirements.txt
bash run_all.sh        # sentence-transformer embeddings (downloads all-mpnet-base-v2 on first run)
bash run_all.sh lsa    # offline: LSA fitted on the study's own transcripts
```

All outputs land in `out/`.

## Inputs (`data/`)

Not stored with the code, because they contain names and emails. This includes `data/private_maps.json`, which holds the name and email lookups the scripts use (survey email aliases, transcript speaker rules, and the extra name spellings removed during de-identification). Copy them from the Project A drive:

| File | Source in Project A drive |
| --- | --- |
| `data/s1.csv`, `data/s6.csv`, `data/s12.csv` | "Session 1 / 6 / 12 (Responses)" sheets, downloaded as CSV. The Session 12 form is reported as Session 10. |
| `data/roster_raw.csv` | Project Manager, "Project A" tab, downloaded as CSV |
| `data/sessions/G{group}_S{session}.txt` | Facilitators Folder > Group N > Session K transcript docs, downloaded as plain text (e.g., `G2_S03.txt`, `G1_S09-12.txt`) |
| `data/feedback_trackA/*.txt` | AI feedback emails folder, Track A files, keeping their Drive names (`<speaker> - Group <g> Session <s> - Track A.txt`) |
| `data/sessions/g8docx/*.docx` | Group 8 Sessions 5–7 Teams transcripts (`G8_DataCollection_S05.docx`, `G8_DataCollection_S06-07.docx`, `G8_S05-07_teams.docx`) |

## Scripts

| Script | What it does | Main outputs |
| --- | --- | --- |
| `01_questionnaires_clean_score.py` | Maps survey emails to the roster, drops duplicates, parses VAS text, scores VAS, Knowledge Integration (Lux), TTURC satisfaction (7 items), trust and respect (4), transdisciplinary integration (15 and 12 items), BFI | `questionnaires_long.csv`, `participant_key.csv`, `cleaning_log.csv` |
| `02_questionnaires_models.py` | Mixed models: score ~ session × track + (1 \| participant), plus sensitivity checks; Cronbach's α; blinding check; BFI | `lmm_results.csv`, `alpha.csv`, `blinding.csv`, `bfi.csv` |
| `03_questionnaires_figure.py` | Track means ± 95% CI over Sessions 1, 6, 10, with per-person lines | `fig_questionnaires.png` |
| `04_sessions_parse.py` | Parses session transcripts into speaker turns | `sess_utterances.csv` |
| `05_sessions_speaker_map.py` | Maps garbled speaker labels to participant IDs; C.H.M. coded as researcher and excluded | `speaker_map.csv`, `session_utterances_mapped.csv`, `session_inventory.csv` |
| `06_sessions_trajectories.py` | Supplementary S4 session-level trajectories: each participant's distance to the rest of their group, and language style matching, per session; mixed models by track | `session_trajectories_data.csv`, `session_trajectories_models.csv` |
| `07_sessions_figure.py` | Session trajectory figure | `fig_S4_session_trajectories_<embedder>.png` |
| `08_feedback_gaps.py` | Aim 3: parses every Track A feedback email into one row per flagged gap; counts by type, session, group; repeat rate; example quotes; figure | `feedback_gaps.csv`, `feedback_gap_types.csv`, `feedback_gap_examples.csv`, `fig_feedback_gap_types.png` |

## Decisions built into the code

- Researcher speech (C.H.M.) is excluded; facilitators are included. A sensitivity model excludes facilitators.
- Sessions 1–8 are the feedback period. All material after Session 8 is pooled as the final session (coded 10). Group 8's three Sept 29 catch-up meetings for Sessions 5–7 are pooled and coded 6.
- A participant-session needs at least 50 words to be analyzed (`--min-words`).
- Speaker labels are mapped to participant IDs with rules kept in the private file `data/private_maps.json` (not in the repository); one ambiguous label in Group 7 Session 5 is resolved there and flagged in `speaker_map.csv`.
- Language style matching uses open lists for nine function-word categories (LIWC-style), not the LIWC dictionary.

## Still to add

- Pre/post monologue analyses (primary own-group specificity, concept-level alignment, pre/post LSM, disfluency) once transcripts arrive.
