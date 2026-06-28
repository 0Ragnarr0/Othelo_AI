# Hybrid Othello Starter (C++ + Python)

This project now includes a starter architecture where:

- C++ handles game loop and user interaction.
- Python handles AI inference and training.

## Folder layout

- `cpp_app/` C++ board/game/bridge code
- `python_ai/` Python inference and training scripts
- `shared/` protocol documentation

## Quick start

Run from workspace root.

1) Train or generate a starter model:

```powershell
python python_ai/train.py --episodes 800
```

2) Build C++ app:

```powershell
cmake -S cpp_app -B build
cmake --build build --config Release
```

3) Run the app:

```powershell
./build/Release/othello_app.exe
```

If your generator is single-config (for example Ninja), the executable may be at:

```powershell
./build/othello_app.exe
```

## Files to extend next

- Add GUI frontend (raylib/SFML/SDL2) in `cpp_app/main.cpp`.
- Replace heuristic in `python_ai/infer.py` with a real model.
- Replace `python_ai/train.py` placeholder with self-play + ML training.
