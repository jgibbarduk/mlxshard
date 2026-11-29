# Demo tape for the README quickstart.
#
# Records the ACTUAL CLI against the ACTUAL running pair — nothing here is
# staged output. Re-record with:
#
#     vhs docs/assets/demo.tape
#
# A tape (not an ad-hoc screen capture) because the demo must not drift from the
# commands it illustrates: when the CLI changes, re-running the tape regenerates
# the GIF and any difference shows up in review.
#
# What it must SHOW, not just assert:
#   * the model is 16.9 GB on a pair whose two Macs are 24 and 16 GiB, so it
#     cannot be served by one machine — sharding is the reason it runs at all;
#   * `ps` reports `pipeline` and `2 ranks up` — the actual topology;
#   * the peer really is serving rank 1 over the Thunderbolt link (`agent status`);
#   * the completion is a real multi-line answer, not the word DONE, so the
#     reader sees a model responding through both machines;
#   * `install --dry-run` is safe to run against a live pair, so the demo can
#     show setup without perturbing what someone else is serving.
#
# Deliberately avoids `mlxshard use`: it restarts the server on a new model, so a
# recording against a live pair would evict what someone else is serving.
Output docs/assets/demo.gif

Set Shell "zsh"
Set FontSize 15
Set Width 960
Set Height 640
Set Padding 18
Set Theme "Dracula"
Set TypingSpeed 55ms
Set Framerate 12

Hide
Type "cd ~/mlxshard && setopt interactive_comments && export PS1='%F{cyan}$ %f' && clear"
Enter
Show

Sleep 500ms
Type "# 16.9 GB of weights, on Macs of 24 and 16 GiB: too big for one"
Enter
Sleep 350ms
Type "mlxshard ls"
Enter
Sleep 3s

Sleep 500ms
Type "# So it runs split in two: pipeline parallelism across the link"
Enter
Sleep 350ms
Type "mlxshard ps"
Enter
Sleep 4s

Sleep 500ms
Type "# The peer is a live process serving rank 1, reachable by name"
Enter
Sleep 350ms
Type "mlxshard agent status"
Enter
Sleep 5s

Sleep 500ms
Type "# A real answer, produced by the pair, through the agent endpoint"
Enter
Sleep 350ms
Type "mlxshard run 'Explain in 4 short bullets what pipeline parallelism across two Macs does.' --max-tokens 160"
Enter
Sleep 12s

Sleep 500ms
Type "# Health that means something: can it generate, and is the peer up?"
Enter
Sleep 350ms
Type "mlxshard doctor"
Enter
Sleep 6s

Sleep 500ms
Type "# One command sets a Mac up; --dry-run shows the plan, writes nothing"
Enter
Sleep 350ms
Type "mlxshard install --dry-run"
Enter
Sleep 4s

Sleep 1500ms
