# Code versions for early runs

Runs made with commit `2605701` or earlier have an empty `git_commit` and `model_commit` in `run.json`. The job couldn't read the code version on the GPU nodes, and the model library no longer reported its own. Later runs record both, along with a hash of the code.

The commits below were worked out afterwards. For each run, only one commit made before the run finished has both the same settings hash and the same dataset hash as its `run.json`. This can't rule out uncommitted edits on the cluster.

| Run | Code | Model revision |
| --- | --- | --- |
| `smoke/greedy/base` | `7ca7800` | `main`, exact version not recorded |
| `smoke/greedy/base-boxed` | `5d28b52` | `7ae5576` |
| `pilot/greedy/base` | `5d28b52` | `7ae5576` |
| `screen_open_before/greedy/base` | `8b71e62` | `7ae5576` |
| `screen_open_after/greedy/base` | `8b71e62` | `7ae5576` |
| `screen_choice_before/greedy/base` | `8b71e62` | `7ae5576` |
| `screen_choice_after/greedy/base` | `8b71e62` | `7ae5576` |
| `confirm_choice/greedy_1024/base` | `3af7a4f` | `7ae5576` |
| `confirm_choice/qwen1.5b_greedy_1024/base` | `558740f` | `989aa79` (1.5B) |
| `check_known_types/greedy_1024/base` | `2605701` | `7ae5576` |
| `check_new_types/greedy_1024/base` | `2605701` | `7ae5576` |

Full model revisions are in the `config` section of each `run.json`. `smoke/greedy/base` used the old prompt and isn't used for any result.
