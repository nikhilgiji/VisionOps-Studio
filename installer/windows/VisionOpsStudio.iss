; VisionOps Studio — Windows Desktop Installer (Inno Setup)
; Features: Install Directory Picker, "Add to PATH", Desktop Shortcut,
; and Automatic Post-Install AI Runtime + Default Model Bootstrap.

#define MyAppName "VisionOps Studio"
#define MyAppVersion "2.0.0"
#define MyAppPublisher "VisionOps Studio (Open Source · Apache-2.0)"
#define MyAppURL "https://github.com/nikhilgiji/visionops-studio"
#define MyAppExeName "visionops-studio-windows.exe"

[Setup]
AppId={{8D6B4A2E-1C3F-4E9B-9A7D-2F5E8C1B4D9A}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
DefaultDirName={localappdata}\VisionOpsStudio
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
OutputDir=..\..\dist
OutputBaseFilename=VisionOpsStudio-Setup
Compression=lzma
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest
ChangesEnvironment=yes

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: checkedonce
Name: "addtopath"; Description: "Add VisionOps Studio to user PATH"; GroupDescription: "System Integration:"; Flags: checkedonce
Name: "installai"; Description: "Download & install AI runtime (PyTorch, SAM 2, Depth Anything V2, Grounding DINO, RT-DETR, ONNX)"; GroupDescription: "AI Runtime & Default Models:"; Flags: checkedonce
Name: "enablegpu"; Description: "Enable NVIDIA CUDA GPU acceleration (auto-detects NVIDIA GPU during setup)"; GroupDescription: "AI Runtime & Default Models:"; Flags: checkedonce

[Files]
Source: "..\..\dist\{#MyAppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\pyproject.toml"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\backend\*"; DestDir: "{app}\backend"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\..\frontend\dist\*"; DestDir: "{app}\frontend\dist"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "bootstrap_runtime.ps1"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}"; Tasks: addtopath; Check: NeedsAddPath('{app}')

[Run]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\bootstrap_runtime.ps1"" -InstallDir ""{app}"" -EnableGpu"; StatusMsg: "Installing AI runtime (GPU if available), FFmpeg, and default open-source models (please wait)..."; Tasks: enablegpu; Flags: runhidden waituntilterminated
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\bootstrap_runtime.ps1"" -InstallDir ""{app}"""; StatusMsg: "Installing AI runtime (CPU), FFmpeg, and default open-source models (please wait)..."; Tasks: not enablegpu; Flags: runhidden waituntilterminated
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[Code]
function NeedsAddPath(Param: string): boolean;
var
  OrigPath: string;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OrigPath) then
  begin
    Result := True;
    exit;
  end;
  Result := Pos(';' + Param + ';', ';' + OrigPath + ';') = 0;
end;
