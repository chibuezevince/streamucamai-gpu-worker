#!/bin/sh
# onnxruntime-gpu[cuda,cudnn] installs the CUDA and cuDNN shared libraries as
# ordinary pip packages under site-packages/nvidia/*/lib. They are not on the
# system loader path, and the CUDA base image sets its own LD_LIBRARY_PATH
# pointing at an older toolkit, which would otherwise win.
#
# Put the pip-installed libraries first so the CUDA provider can actually load.
NVIDIA_LIBS=$(python -c "import glob; print(':'.join(sorted(glob.glob('/usr/local/lib/python3.11/dist-packages/nvidia/*/lib'))))")

if [ -n "$NVIDIA_LIBS" ]; then
    export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
fi

exec python worker.py
