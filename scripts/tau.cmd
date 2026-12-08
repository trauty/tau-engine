@echo off
rem works with the engine it belongs to, run it from a game project:
rem   tau configure [options]   record this engine in the project; options go to `xmake f`, -m defaults to the editor's
rem   tau build [options]       configure, then build
rem   tau open [project]        open the project in this engine's editor
rem   tau package               a standalone build into dist\<project>\, ready to ship
rem   tau <anything else>       passed to xmake
setlocal

for %%I in ("%~dp0..") do set "engine_dir=%%~fI"

where xmake >nul 2>nul
if errorlevel 1 (
    echo tau: xmake was not found on PATH, install it from https://xmake.io 1>&2
    exit /b 1
)

rem the options after the command as typed: cmd splits %1 %2 ... at = too, so they are not rebuilt from those
set "args=%*"
set "command=%~1"
call set "options= %%args:*%command%=%%"

if /i "%command%"=="configure" goto cmd_configure
if /i "%command%"=="build" goto cmd_build
if /i "%command%"=="open" goto cmd_open
if /i "%command%"=="package" goto cmd_package
call xmake %*
exit /b %errorlevel%

:cmd_configure
call :configure
exit /b %errorlevel%

:cmd_build
call :configure
if errorlevel 1 exit /b %errorlevel%
call xmake build -P .
exit /b %errorlevel%

:cmd_package
call xmake lua -P . "%engine_dir%\xmake\package.lua"
exit /b %errorlevel%

:cmd_open
call :find_editor
if not defined editor (
    echo tau: no editor found in %engine_dir%, build the engine first 1>&2
    exit /b 1
)
set "project=%~2"
if not defined project set "project=."
"%editor%" "%project%"
exit /b %errorlevel%

:configure
set "mode="
set "mode_option="
if "%options:-m =%"=="%options%" if "%options:--mode=%"=="%options%" call :default_mode
if defined mode set "mode_option=-m %mode%"
call xmake f -P . -y %mode_option% "--tau_engine_dir=%engine_dir%"%options%
exit /b %errorlevel%

rem a project must be built in its editor's mode
:default_mode
set "mode=release"
call :find_editor
if not defined editor exit /b 0
for %%D in ("%editor%") do set "editor_dir=%%~dpD"
for %%D in ("%editor_dir:~0,-1%") do set "mode=%%~nxD"
exit /b 0

rem the most recently built editor
:find_editor
set "editor="
set "pattern=%engine_dir:'=''%\build\*\*\*\tau-editor.exe"
for /f "usebackq delims=" %%E in (`powershell -NoProfile -Command "Get-Item -Path '%pattern%' -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName"`) do set "editor=%%E"
exit /b 0
