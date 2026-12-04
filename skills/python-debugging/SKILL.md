---
name: python-debugging
description: Find the cause of a failing Python program or test before changing code.
---
1. Reproduce: run the failing command and keep the exact traceback.
2. Read the frame where the exception is raised and the frame of our code just above it.
3. State one hypothesis about the wrong value and check it with a print or a tiny `run_python` snippet.
4. Fix the cause, not the symptom; rerun the same command.
5. Run the whole test suite once more to catch regressions.
