# Third-party notices

The C++ in this folder is under the Apache License 2.0 (`LICENSE` at the repository's root). It uses the following, fetched at configure time by CMake's FetchContent and pinned to a release tag (`cmake/dependencies.cmake`). Nothing of them is copied into this repository.

| Component | Version | License | Used for | Source |
| --- | --- | --- | --- | --- |
| Eigen | 3.4.0 | MPL-2.0 | Fixed-size linear algebra in the iLQR (the library) | https://gitlab.com/libeigen/eigen |
| GoogleTest | 1.15.2 | BSD-3-Clause | The tests only | https://github.com/google/googletest |
| nlohmann/json | 3.11.3 | MIT | Reading the fixtures in the tests only | https://github.com/nlohmann/json |

Eigen is under the Mozilla Public License 2.0, a file-level copyleft: if you change Eigen's own files and distribute the result you must share those changes, and this project does not change them. The library `cenovec_ilqr` includes Eigen's headers; the MPL-2.0 does not extend to our files.

The algorithms are ports of the Cenovec site's own TypeScript, which implements methods from the papers cited in `docs/ilqr.md` and `docs/hybrid_astar.md`. The cart-pole's equations and constraints are those of safe-control-gym (Brunke, Greeff, Hall, Yuan, Zhou, Panerati and Schoellig; MIT, https://github.com/learnsyslab/safe-control-gym), written here from the definitions, not copied.
