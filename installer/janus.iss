; Janus installer (Inno Setup 6).
; Built by tools/package.py from the files it assembles in target\package\janus-<version>,
; or by hand:  ISCC /DAppVersion=1.0.0 /DBuildDir=..\target\package\janus-1.0.0 installer\janus.iss

#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif
#ifndef BuildDir
  #define BuildDir "..\target\package\janus-" + AppVersion
#endif

[Setup]
; A new product id: Janus replaces tsv (its name up to 0.16), see UninstallOldTsv.
AppId={{A23C65D1-3DC2-4961-A13E-AC598076B4C4}
AppName=Janus
AppVersion={#AppVersion}
AppVerName=Janus {#AppVersion}
AppComments=Raster time series analysis: change detection and validation (GDAL, GPU, Zeit)
AppPublisherURL=https://github.com/sacridini/janus
DefaultDirName={autopf}\Janus
DefaultGroupName=Janus
DisableProgramGroupPage=yes
; Per-user install by default (no administrator prompt).
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ChangesEnvironment=yes
ChangesAssociations=yes
SetupIconFile=..\resources\janus.ico
UninstallDisplayIcon={app}\janus.exe
OutputDir=..\dist
OutputBaseFilename=janus-{#AppVersion}-setup
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "addtopath"; Description: "Add jn to PATH (run ""jn folder\"" from a terminal; no DLL of Janus's goes on PATH)"
Name: "contextmenu"; Description: "Add ""Open in Janus"" to the context menu of folders and rasters"
; only where QGIS was opened once; not ticked: it changes another program's folder. An update keeps the choice made
Name: "qgisplugin"; Description: "Add Janus's tools to QGIS (the Processing toolbox of QGIS 3.34 or later)"; Flags: unchecked; Check: QgisHere
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[Files]
Source: "{#BuildDir}\janus.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#BuildDir}\jn.com"; DestDir: "{app}"; Flags: ignoreversion
; the folder on PATH: jn.com alone (it imports only Windows' DLLs), see UpdatePath
Source: "{#BuildDir}\bin\jn.com"; DestDir: "{app}\bin"; Flags: ignoreversion
Source: "{#BuildDir}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#BuildDir}\THIRD_PARTY_NOTICES.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#BuildDir}\*.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#BuildDir}\share\*"; DestDir: "{app}\share"; Flags: ignoreversion recursesubdirs createallsubdirs
; the tools of the QGIS plugin, read there by the loader that `janus qgis install` puts into QGIS's profiles
Source: "{#BuildDir}\qgis\*"; DestDir: "{app}\qgis"; Flags: ignoreversion recursesubdirs createallsubdirs
; GDAL drivers built as plugins (NetCDF, HDF5)
Source: "{#BuildDir}\gdalplugins\*"; DestDir: "{app}\gdalplugins"; Flags: ignoreversion skipifsourcedoesntexist

[InstallDelete]
; the private Python runtime of the versions before 1.0 (Zeit is part of the program now)
Type: filesandordirs; Name: "{app}\runtime"
; the QGIS tools of the version before: none of its files left among the new ones
Type: filesandordirs; Name: "{app}\qgis\janus_processing"

[Icons]
Name: "{autoprograms}\Janus"; Filename: "{app}\janus.exe"
Name: "{autodesktop}\Janus"; Filename: "{app}\janus.exe"; Tasks: desktopicon

[Registry]
; PATH: in [Code] (UpdatePath)
; Right click > "Open in Janus" on folders and rasters
Root: HKA; Subkey: "Software\Classes\Directory\shell\Janus"; ValueType: string; ValueName: ""; ValueData: "Open in Janus"; Flags: uninsdeletekey; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\Directory\shell\Janus"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\janus.exe"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\Directory\shell\Janus\command"; ValueType: string; ValueName: ""; ValueData: """{app}\janus.exe"" ""%1"""; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.tif\shell\Janus"; ValueType: string; ValueName: ""; ValueData: "Open in Janus"; Flags: uninsdeletekey; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.tif\shell\Janus"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\janus.exe"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.tif\shell\Janus\command"; ValueType: string; ValueName: ""; ValueData: """{app}\janus.exe"" ""%1"""; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.tiff\shell\Janus"; ValueType: string; ValueName: ""; ValueData: "Open in Janus"; Flags: uninsdeletekey; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.tiff\shell\Janus"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\janus.exe"; Tasks: contextmenu
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.tiff\shell\Janus\command"; ValueType: string; ValueName: ""; ValueData: """{app}\janus.exe"" ""%1"""; Tasks: contextmenu

[Run]
; the user's QGIS profiles, not the administrator's
Filename: "{app}\janus.exe"; Parameters: "qgis install"; StatusMsg: "Adding Janus's tools to QGIS..."; Flags: runhidden runasoriginaluser; Tasks: qgisplugin
Filename: "{app}\janus.exe"; Description: "{cm:LaunchProgram,Janus}"; Flags: nowait postinstall skipifsilent
; an update from Janus itself (Help > Check for updates runs this installer silently with /RELAUNCH): Janus opened
; again, as the user and not as the administrator an install for all users asked for
Filename: "{app}\janus.exe"; Flags: nowait runasoriginaluser; Check: Relaunch

[UninstallRun]
; the plugin out of QGIS's profiles, but for one that uses another Janus
Filename: "{app}\janus.exe"; Parameters: "qgis remove --of-this-janus"; Flags: runhidden; RunOnceId: "QgisPlugin"

[Code]
// tsv (Janus's name up to 0.16) is uninstalled first, silently, so that its
// files, PATH entry and "Open in tsv" menu entries do not stay behind. Its data
// folder (%LOCALAPPDATA%\tsv) is kept: Janus takes it over when it first starts.
const
  OldTsvKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{B2E4C7A9-5D13-4F6E-8A2B-9C1D3E5F7A80}_is1';

procedure UninstallOldTsv;
var
  Cmd: String;
  Code: Integer;
begin
  if not RegQueryStringValue(HKCU, OldTsvKey, 'UninstallString', Cmd) then
    if not RegQueryStringValue(HKLM, OldTsvKey, 'UninstallString', Cmd) then exit;
  Exec(RemoveQuotes(Cmd), '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART', '', SW_HIDE, ewWaitUntilTerminated, Code);
end;

// Before anything is copied (also for silent installs).
function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  UninstallOldTsv;
end;

// Run by Janus to update itself (update.rs): open it again once installed.
function Relaunch: Boolean;
begin
  Result := Pos('/RELAUNCH', Uppercase(GetCmdTail)) > 0;
end;

// Whether this user has a profile of QGIS 3 or 4 (JANUS_QGIS_PROFILES: another folder of them, qgis_plugin.rs).
function QgisHere: Boolean;
var
  Dir: String;
begin
  Dir := GetEnv('JANUS_QGIS_PROFILES');
  if Dir = '' then Dir := GetEnv('APPDATA') + '\QGIS';
  Result := DirExists(Dir + '\QGIS3\profiles') or DirExists(Dir + '\QGIS4\profiles');
end;

// The last page says how to switch the plugin on: QGIS leaves that to its user.
procedure CurPageChanged(CurPageID: Integer);
begin
  if (CurPageID = wpFinished) and WizardIsTaskSelected('qgisplugin') then
  begin
    WizardForm.FinishedLabel.Caption := WizardForm.FinishedLabel.Caption + #13#10 +
      'In QGIS (closed and opened again if it is open), tick Janus in Plugins > Manage and Install Plugins > ' +
      'Installed. Its tools are then in the Processing toolbox.' + #13#10;
    // the label as tall as its text, "Launch Janus" below it
    WizardForm.IncTopDecHeight(WizardForm.RunList, WizardForm.AdjustLabelHeight(WizardForm.FinishedLabel));
  end;
end;

function EnvKey(Param: String): String;
begin
  if IsAdminInstallMode then
    Result := 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment'
  else
    Result := 'Environment';
end;

function EnvRoot: Integer;
begin
  if IsAdminInstallMode then Result := HKEY_LOCAL_MACHINE else Result := HKEY_CURRENT_USER;
end;

// A PATH entry compared with a folder: case and a trailing backslash aside.
function SameDir(Entry, Dir: String): Boolean;
begin
  Entry := Trim(Entry);
  if (Length(Entry) > 0) and (Entry[Length(Entry)] = '\') then
    Entry := Copy(Entry, 1, Length(Entry) - 1);
  Result := CompareText(Entry, Dir) = 0;
end;

// PATH (the user's or the system's, as the install mode) without the entries that are the install folder or its bin\,
// and with bin\ at its end when Add is set. Up to 1.7 the install folder itself was on PATH, with every DLL Janus
// carries (GDAL, PROJ, curl, sqlite, the VC runtime...): other programs found them there in place of their own, as
// a conda environment's Python importing rasterio ("DLL load failed while importing _warp: The specified procedure
// could not be found"). Now only bin\ is, with jn.com alone in it.
procedure UpdatePath(Add: Boolean);
var
  Path, Rest, Entry, Kept, App, Bin: String;
  P: Integer;
  Changed: Boolean;
begin
  if not RegQueryStringValue(EnvRoot, EnvKey(''), 'Path', Path) then Path := '';
  App := ExpandConstant('{app}');
  Bin := App + '\bin';
  Kept := '';
  Changed := False;
  Rest := Path;
  while Rest <> '' do
  begin
    P := Pos(';', Rest);
    if P > 0 then
    begin
      Entry := Copy(Rest, 1, P - 1);
      Delete(Rest, 1, P);
    end else
    begin
      Entry := Rest;
      Rest := '';
    end;
    if SameDir(Entry, App) or SameDir(Entry, Bin) then
      Changed := True
    else if Trim(Entry) <> '' then
    begin
      if Kept <> '' then Kept := Kept + ';';
      Kept := Kept + Entry;
    end;
  end;
  if Add then
  begin
    if Kept <> '' then Kept := Kept + ';';
    Kept := Kept + Bin;
    Changed := True;
  end;
  if Changed then
    RegWriteExpandStringValue(EnvRoot, EnvKey(''), 'Path', Kept);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then UpdatePath(WizardIsTaskSelected('addtopath'));
end;

// Remove the install folder (older versions) and its bin\ from PATH on uninstall.
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then UpdatePath(False);
end;
