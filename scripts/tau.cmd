@echo off
rem works with the engine it belongs to, run it from a game project:
rem   tau configure [options]   record this engine in the project; options go to `xmake f`, -m defaults to the editor's
rem   tau build [options]       configure, then build
rem   tau open [project]        open the project in this engine's editor
rem   tau package               a standalone build into dist\<project>\, ready to ship
rem   tau toolchain fetch^|status [--platform=windows^|linux] [--accept-license]
rem                             fills or checks the engine's toolchain\ (xmake, LLVM, Microsoft's SDK)
rem   tau <anything else>       passed to xmake
setlocal

for %%I in ("%~dp0..") do set "engine_dir=%%~fI"

if /i "%~1"=="toolchain" goto cmd_toolchain

rem the engine folder's own xmake first (tau toolchain fetch)
set "xmake=%engine_dir%\toolchain\windows\xmake\xmake.exe"
if exist "%xmake%" goto have_xmake
set "xmake=xmake"
where xmake >nul 2>nul
if errorlevel 1 (
    echo tau: no xmake: run "tau toolchain fetch --accept-license", or install it from https://xmake.io 1>&2
    exit /b 1
)
:have_xmake

rem the options after the command as typed: cmd splits %1 %2 ... at = too, so they are not rebuilt from those
set "args=%*"
set "command=%~1"
call set "options= %%args:*%command%=%%"

if /i "%command%"=="configure" goto cmd_configure
if /i "%command%"=="build" goto cmd_build
if /i "%command%"=="open" goto cmd_open
if /i "%command%"=="package" goto cmd_package
call "%xmake%" %*
exit /b %errorlevel%

:cmd_configure
call :configure
exit /b %errorlevel%

:cmd_build
call :configure
if errorlevel 1 exit /b %errorlevel%
call "%xmake%" build -P .
exit /b %errorlevel%

:cmd_package
call "%xmake%" lua -P . "%engine_dir%\xmake\package.lua"
exit /b %errorlevel%

:cmd_toolchain
set "args=%*"
call set "options=%%args:*toolchain=%%"
set "binary=tau-toolchain.exe"
call :find_binary
if not defined found (
    echo tau: no tau-toolchain found in %engine_dir%, build the engine first 1>&2
    exit /b 1
)
"%found%"%options%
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
call "%xmake%" f -P . -y %mode_option% "--tau_engine_dir=%engine_dir%"%options%
exit /b %errorlevel%

rem a project must be built in its editor's mode
:default_mode
set "mode=release"
call :find_editor
if not defined editor exit /b 0
for %%D in ("%editor%") do set "editor_dir=%%~dpD"
for %%D in ("%editor_dir:~0,-1%") do set "mode=%%~nxD"
exit /b 0

rem the engine's editor
:find_editor
set "binary=tau-editor.exe"
call :find_binary
set "editor=%found%"
exit /b 0

rem the engine's %binary%, release build first (plain batch: PowerShell is often locked on managed PCs)
:find_binary
set "found="
for %%M in (release releasedbg debug) do (
    if not defined found if exist "%engine_dir%\build\windows\x64\%%M\%binary%" set "found=%engine_dir%\build\windows\x64\%%M\%binary%"
)
exit /b 0
