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
# Deliberately avoids `mlxshard use`: it restarts the server on a new model, so a
# recording against a live pair would evict what someone else is serving. Every
# command here is read-only except the completion and the autostart install.
Output docs/assets/demo.gif

Set Shell "zsh"
Set FontSize 15
Set Width 1100
Set Height 640
Set Padding 18
Set Theme "Catppuccin Mocha"
Set TypingSpeed 55ms
Set Framerate 24

Hide
Type "cd ~/mlxshard && setopt interactive_comments && export PS1='$ ' && clear"
Enter
Show

Sleep 400ms
Type "# What can this pair serve, and how big a window is real?"
Enter
Sleep 350ms
Type "mlxshard ls"
Enter
Sleep 3s

Sleep 500ms
Type "# Proved, not assumed: every gate a serving model must pass"
Enter
Sleep 350ms
Type "mlxshard show GLM-4.7-Flash-MLX-4bit"
Enter
Sleep 3s

Sleep 500ms
Type "# One completion, through the endpoint your editor uses"
Enter
Sleep 350ms
Type "mlxshard run 'Reply with the single word DONE.'"
Enter
Sleep 7s

Sleep 500ms
Type "# The only honest health check: can it generate a token?"
Enter
Sleep 350ms
Type "mlxshard doctor"
Enter
Sleep 6s

Sleep 500ms
Type "# Install as a login service, so it survives a reboot"
Enter
Sleep 350ms
Type "mlxshard autostart --action install"
Enter
Sleep 3s

Sleep 1500ms
