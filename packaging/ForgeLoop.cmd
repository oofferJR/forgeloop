@echo off
setlocal EnableExtensions
title ForgeLoop

REM =================================================================================================
REM  ForgeLoop - the double-click launcher. No build, no install step, no terminal required.
REM
REM  WHAT IT DOES, in order:
REM    1. works out where the ForgeLoop checkout is, from the location of THIS FILE
REM    2. switches the console to UTF-8 so the block-letter wordmark renders as blocks
REM    3. finds a Python interpreter - the checkout's virtual environment first, PATH second
REM    4. runs the terminal UI
REM    5. puts the console's code page back, and PAUSES if anything went wrong
REM
REM  WHY EACH OF THOSE IS THE WAY IT IS:
REM
REM  (1) Everything is anchored to %~dp0 - the directory this .cmd lives in - and NOTHING is
REM      anchored to the current directory. Explorer usually starts a double-clicked batch file in
REM      its own folder, but "usually" is not a guarantee: a shortcut can set any "Start in" folder,
REM      and a file opened from a network location can start in C:\Windows\system32. A launcher that
REM      assumes the working directory works on the developer's machine and fails on the user's.
REM
REM  (2) The wordmark is drawn with U+2588 FULL BLOCK and friends. A Windows console defaults to a
REM      legacy OEM code page - 437 or 850 in the West, 932/936/949 elsewhere - which cannot encode
REM      those characters, so Python raises UnicodeEncodeError mid-frame and the user sees a
REM      traceback where a logo should be. chcp 65001 plus PYTHONIOENCODING=utf-8 fixes the encode
REM      side. The FONT is a separate problem this file cannot solve: a console still set to Raster
REM      Fonts has no glyph for a full block and will draw a hollow rectangle. The UI detects that
REM      case and falls back to an ASCII wordmark on its own - see use_ascii() in
REM      forgeloop/tui/logo.py, which probes the stream's encoding rather than the font.
REM
REM  (3) The checkout's own .venv wins over anything on PATH, unconditionally. A system Python that
REM      happens to be first on PATH is very likely NOT the one ForgeLoop's dependencies were
REM      installed into, and picking it turns a working checkout into an ImportError. The PATH
REM      fallbacks are PROBED by running them rather than located with `where`, because `where
REM      python` finds the Microsoft Store app-execution stub on a machine with no real Python, and
REM      running that stub opens the Store instead of starting anything.
REM
REM      The search order lives in TWO places - here, and VENV_CANDIDATES / FALLBACK_COMMANDS in
REM      packaging/launcher.py - because a batch file has to find Python before any Python can run.
REM      The blocks below are marked so tests/test_packaging.py can read them out of this file and
REM      assert they still match the Python copy. Edit one, edit the other, or the test fails.
REM
REM  (5) PAUSE ON ERROR is the entire reason this file is comfortable to double-click. Without it a
REM      failure is a console window that appears and vanishes in 200ms, and the user has no idea
REM      what happened. There is deliberately no pause on SUCCESS: quitting the UI should close the
REM      window, the way quitting any other program does.
REM =================================================================================================


REM --- (1) Anchor to this file, never to the working directory --------------------------------------
set "FL_ROOT=%~dp0.."
for %%I in ("%FL_ROOT%") do set "FL_ROOT=%%~fI"

if not exist "%FL_ROOT%\forgeloop\tui\app.py" (
  echo.
  echo   ForgeLoop.cmd has to stay inside the ForgeLoop folder.
  echo.
  echo   It looked for:
  echo     %FL_ROOT%\forgeloop\tui\app.py
  echo   and did not find it, which almost always means this file was copied somewhere
  echo   on its own. Move it back next to the rest of ForgeLoop - or, if you want it on
  echo   your desktop, right-click it, "Copy", then "Paste shortcut" where you want it.
  echo.
  pause
  exit /b 2
)


REM --- (2) UTF-8 console, remembering what to put back ----------------------------------------------
set "FL_OLDCP="
for /f "tokens=2 delims=:" %%A in ('chcp 2^>nul') do (
  for /f "tokens=1 delims=. " %%B in ("%%A") do set "FL_OLDCP=%%B"
)
>nul 2>&1 chcp 65001

set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
if defined PYTHONPATH (set "PYTHONPATH=%FL_ROOT%;%PYTHONPATH%") else (set "PYTHONPATH=%FL_ROOT%")
cd /d "%FL_ROOT%"


REM --- (3) Find an interpreter ----------------------------------------------------------------------
set "FL_PY="
set "FL_PYARGS="

REM FL-CANDIDATES-BEGIN   mirrors VENV_CANDIDATES in packaging/launcher.py - keep in sync
if not defined FL_PY if exist "%FL_ROOT%\.venv\Scripts\python.exe" set "FL_PY=%FL_ROOT%\.venv\Scripts\python.exe"
if not defined FL_PY if exist "%FL_ROOT%\venv\Scripts\python.exe" set "FL_PY=%FL_ROOT%\venv\Scripts\python.exe"
REM FL-CANDIDATES-END

REM FL-FALLBACKS-BEGIN    mirrors FALLBACK_COMMANDS in packaging/launcher.py - keep in sync
REM   FL_PYARGS carries its OWN leading space so an empty value does not print a double space.
if not defined FL_PY (py -3 -c "import sys" >nul 2>&1 && (set "FL_PY=py" & set "FL_PYARGS= -3"))
if not defined FL_PY (python -c "import sys" >nul 2>&1 && set "FL_PY=python")
REM FL-FALLBACKS-END

if not defined FL_PY (
  echo.
  echo   ForgeLoop could not find Python on this machine.
  echo.
  echo   Install it from https://www.python.org/downloads/ - version 3.10 or newer - and
  echo   tick "Add python.exe to PATH" in the installer. Then double-click this file again.
  echo.
  echo   Searched for a virtual environment at:
  echo     %FL_ROOT%\.venv\Scripts\python.exe
  echo     %FL_ROOT%\venv\Scripts\python.exe
  echo   and for "py -3" and "python" on PATH.
  echo.
  call :FL_RESTORE_CP
  pause
  exit /b 9009
)


REM --- (4) Run it -----------------------------------------------------------------------------------
"%FL_PY%"%FL_PYARGS% -m forgeloop.tui.app %*
set "FL_RC=%ERRORLEVEL%"


REM --- (5) Restore the console, and stay open if something broke ------------------------------------
call :FL_RESTORE_CP

if not "%FL_RC%"=="0" (
  echo.
  echo   ForgeLoop exited with code %FL_RC%. The lines above this one are the reason.
  echo.
  echo   The two things that usually cause it:
  echo     - dependencies are not installed yet. Fix:
  echo         "%FL_PY%"%FL_PYARGS% -m pip install -e "%FL_ROOT%"
  echo     - the Python it found is older than 3.10. Check:
  echo         "%FL_PY%"%FL_PYARGS% --version
  echo.
  pause
)

exit /b %FL_RC%


:FL_RESTORE_CP
REM Only restore a code page we actually parsed as a number. `chcp` prints a localised sentence and
REM the parse above can legitimately come back empty on some locales; putting back an empty or
REM non-numeric value would be worse than leaving the console in UTF-8.
if not defined FL_OLDCP goto :eof
echo(%FL_OLDCP%| findstr /r /c:"^[0-9][0-9]*$" >nul 2>&1 && >nul 2>&1 chcp %FL_OLDCP%
goto :eof
