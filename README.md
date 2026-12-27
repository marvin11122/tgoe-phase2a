# TGOE Phase 2a — Non-commuting multi-rotor compression in Cl(1,3)

CUDA (sm_80+) + C++20. Compresses a sequence of rotors in Minkowski spacetime algebra
Cl(1,3) into a single rotor using a Magnus expansion (first + second order) to capture
non-commutativity.

## Build
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/tgoe_phase2a
```
Requires CUDA 12+, sm_80+ GPU.