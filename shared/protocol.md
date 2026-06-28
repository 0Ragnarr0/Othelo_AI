# C++ <-> Python move protocol

This starter uses a simple command-line protocol:

- C++ command:
  - `python python_ai/infer.py --board <64_chars> --player <B_or_W>`
- Python output:
  - `row col`
  - Example: `2 3`
  - `-1 -1` means no legal move (pass)

Board encoding:

- 64 characters, row-major order.
- Values:
  - `B` = black
  - `W` = white
  - `.` = empty

Example start board encoding:

`...........................WB......BW...........................`
