# Ubuntu 26.04 setup

This workspace targets ROS 2 Lyrical on Ubuntu 26.04. The dev container is the
recommended reproducible environment; a native installation uses the same
commands.

```bash
./scripts/setup_ubuntu.bash
./scripts/workspace.bash build
```

Before invoking ROS tools directly, source both the ROS installation and the
built workspace:

```bash
source /opt/ros/lyrical/setup.bash
source install/setup.bash
```

Run the complete software test suite with:

```bash
./scripts/workspace.bash test
```

Gazebo tests additionally require permission to create DDS sockets and write
simulator logs. Formal studies must use the frozen manifests and preserve every
failed or partial run under `results/`.

IEEE conference manuscript compilation additionally requires an IEEEtran-capable TeX
distribution, `latexmk`, BibTeX, and Poppler's `pdfinfo`. Trial recording and
evaluation do not require TeX; the manuscript phase produces source plus a
mechanical PDF checker.
