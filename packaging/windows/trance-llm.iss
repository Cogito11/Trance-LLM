; Inno Setup script for the Trance LLM Windows installer. tools/build_installer.py compiles it and supplies the values
; the #ifndef block below asks for. It installs the program folder tools/build_windows.py made, for the current user only
; (no administrator prompt, which is what lets Settings > Check for updates install a newer installer silently).
;
; The installer never touches the project folder (configs, data, models): that lives in Documents\Trance LLM, made by the
; app on first run, so upgrading and uninstalling leave your chats, models and settings alone.
#ifndef AppVersion
  #error Build this through tools/build_installer.py, which supplies AppVersion, NumericVersion, AppSource, SourceRoot, OutputDir and OutputName.
#endif
#define AppName "Trance LLM"
#define AppExe "TranceLLM.exe"
#define RepoUrl "https://github.com/Cogito11/Trance-LLM"

[Setup]
; Never change AppId: it is how a newer installer recognises the copy it should upgrade.
AppId={{823CAFFE-B446-4202-A2F1-F4C89F655403}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Cole Bishop
AppPublisherURL={#RepoUrl}
AppSupportURL={#RepoUrl}/issues
AppUpdatesURL={#RepoUrl}/releases
VersionInfoVersion={#NumericVersion}
DefaultDirName={autopf}\{#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputDir}
OutputBaseFilename={#OutputName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\{#AppExe}
LicenseFile={#SourceRoot}\LICENSE
CloseApplications=yes
RestartApplications=no
#ifdef IconFile
SetupIconFile={#IconFile}
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; Flags: unchecked

[Files]
Source: "{#AppSource}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
; One word that tells the app it was installed by this installer, so Settings updates it by running a newer installer.
Source: "{#SourceRoot}\packaging\windows\install-kind.txt"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "Start {#AppName}"; Flags: nowait postinstall skipifsilent
; An update started from Settings runs this installer silently with /RELAUNCH=1, so the app opens again when it is done.
Filename: "{app}\{#AppExe}"; Flags: nowait; Check: RelaunchRequested

[UninstallDelete]
Type: filesandordirs; Name: "{app}\_internal"

[Code]
function RelaunchRequested: Boolean;
begin
  Result := ExpandConstant('{param:RELAUNCH|0}') = '1';
end;
