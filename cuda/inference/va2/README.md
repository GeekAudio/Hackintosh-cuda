# Source and packaging for v0.2.11

On Intel macOS, run `bash cuda/inference/package-v0211.sh BASE.zip VA2.zip OUT`
from a clean release checkout, with an existing empty output directory. Inputs:

- [v0.2.10 inference ZIP](https://github.com/GeekAudio/Hackintosh-cuda/releases/download/v0.2.10/Hackintosh-cuda-v0.2.10.zip)
- [community-tested sm_86 VA2 overlay](https://github.com/user-attachments/files/36784401/Hackintosh-cuda-issue6-va2-sm86.zip)

The packager checks both SHA-256 values, verifies signed binaries and the
manifest, then produces a standalone ZIP. The reference inputs retain the exact
binaries tested on RTX 3060 and 3080. The packaging revision is in VERSION;
component source revisions are separate. For the shipped sm_86 driver, apply
`driver-va2-c1d2.patch` to the exact commit in PROVENANCE.txt, not a newer
driver checkout. For the completion entry, substitute `llama-completion-main.cpp`
for llama.cpp b12921's `tools/completion/main.cpp` and include the parent
`va-entry.h`. The CUDA code in this repository carries the same entry contract.
Run `bash cuda/tests/inference-va-entry-host.sh` to test bounded collisions
and that a model error is never retried. PR #7 is a source port; this ZIP does
not add a Turing profile.
