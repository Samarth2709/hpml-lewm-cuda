# The 288-episode test set

Every task-success number in this project uses this test set: 96 PushT start states, each run with 3 planner seeds (42, 43 and 44), for 288 episodes. In the code it is called `eval96`.

The data file is `pusht_96_episode_evaluation_cohort.npz` (SHA-256 `0a7e80f12cdbd06c87367b7f3e184271d903e916ff3b95be47a8186486dc488a`). The model loader checks this hash before use.

## How the 96 episodes were chosen

The PushT expert dataset has 18,685 episodes. We split them into the same 24 groups (strata) as our earlier 24-episode development set, and took 4 episodes from each group.

The rule in `selection_rule.json` was written before any episode was read. In each group it walks a fixed candidate order and takes the first 4 episodes that:

- are at least 26 steps long and have a valid start state;
- are not one of the 24 development episodes or the 4 tuning episodes (IDs 0, 1000, 5000, 10000);
- have a start position different from every episode already used (tolerance 1 pixel and 0.01 rad).

Planner results were never looked at during selection.

## Repeated episodes

The dataset stores 185 blocks of 101 episodes. Episodes in a block are copies of one demonstration. The rule's start-position test skips these copies, so every chosen episode is the first of a new block (its ID is a multiple of 101). The 96 test episodes, 24 development episodes and 4 tuning episodes are 124 different demonstrations. The closest two start states differ by 14.3 pixels.

## Where the data came from

1. The rule names the original HDF5 file on Google Drive. Drive hit its download quota after 26 KB of metadata, before any episode was read.
2. We read the same episodes from the Hugging Face copy, `galilai-group/lewm-pusht` at revision `ea321e392348e3c65a18ab0d685f00e57be2c3e0`. It has the same row and episode counts. `source_mirror.json` records this change of source. The rule did not change.
3. Before reading any test episode, we checked the copy against the 28 episodes we already had from the original file (`mirror_validation.json`):
   - states, actions and episode boundaries were bit-identical;
   - images differ slightly (mean absolute difference about 0.12), because the copy stores each frame as JPEG.
4. In total the selection downloaded about 28 MB, under the rule's 300 MB cap.

## Sanity checks

- The recorded expert actions solve all 96 episodes, first success at step 20 to 25 (`expert_control_check.json`).
- Rendered start frames match the recorded ones as closely as on the development set (median error 0.54).
- Episode lengths range from 49 to 246 steps.

## Files

| File | Content |
| --- | --- |
| `pusht_96_episode_evaluation_cohort.npz` | The test set: IDs, groups, states, actions and frames of steps 0, 24 and 25 |
| `selection_rule.json` | The fixed selection rule |
| `cohort_manifest.json` | Source, revision, episode list, file hashes and download totals |
| `source_mirror.json` | Record of the switch from Google Drive to the Hugging Face copy |
| `mirror_validation.json` | The 28-episode check of the copy |
| `validation_report.json` | Offline checks of the data file |
| `expert_control_check.json` | Expert action replay on all 96 episodes |

The download and selection scripts are not part of this repository. The data file and its hash are enough to run every evaluation.
