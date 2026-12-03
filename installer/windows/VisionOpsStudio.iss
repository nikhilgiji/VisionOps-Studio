; VisionOps Studio — Windows Desktop Installer (Inno Setup)
; Fixes WIN-002, WIN-003, WIN-004, WIN-013, WIN-R03, WIN-R06

#define MyAppName "VisionOps Studio"
#define MyAppVersion "2.0.0"
#define MyAppPublisher "VisionOps Studio (Open Source · Apache-2.0)"
#define MyAppURL "https://github.com/nikhilgiji/VisionOps-Studio"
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
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ChangesEnvironment=yes
CloseApplications=yes
CloseApplicationsFilter=*.exe

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: checkedonce
Name: "addtopath"; Description: "Add VisionOps Studio to user PATH (removed cleanly on uninstall)"; GroupDescription: "System Integration:"; Flags: checkedonce
Name: "installai"; Description: "Download & install AI runtime & default models (PyTorch, SAM 2, Depth Anything V2, Grounding DINO, RT-DETR, ONNX)"; GroupDescription: "AI Runtime & Default Models:"; Flags: checkedonce
Name: "enablegpu"; Description: "Enable NVIDIA CUDA 12.4 GPU acceleration (requires AI runtime & NVIDIA GPU)"; GroupDescription: "AI Runtime & Default Models:"; Flags: checkedonce

[Files]
Source: "..\..\dist\{#MyAppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\pyproject.toml"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\backend\*"; DestDir: "{app}\backend"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\..\frontend\dist\*"; DestDir: "{app}\frontend\dist"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "bootstrap_runtime.ps1"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent; Check: WasBootstrapSuccessful

[Code]
var
  BootstrapSucceeded: Boolean;

function WasBootstrapSuccessful: Boolean;
begin
  Result := BootstrapSucceeded;
end;

function IsDirWritable(DirPath: String): Boolean;
var
  ProbeFile: String;
begin
  Result := False;
  if not DirExists(DirPath) then
  begin
    if not ForceDirectories(DirPath) then
      Exit;
  end;
  ProbeFile := AddBackslash(DirPath) + '.vo_install_write_test';
  if SaveStringToFile(ProbeFile, 'ok', False) then
  begin
    DeleteFile(ProbeFile);
    Result := True;
  end;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if CurPageID = wpSelectDir then
  begin
    if not IsDirWritable(WizardDirValue) then
    begin
      MsgBox(
        'The selected installation folder is not writable with your current user permissions:' + #13#10 +
        WizardDirValue + #13#10#13#10 +
        'Please choose a user-writable folder such as ' + ExpandConstant('{localappdata}\VisionOpsStudio') + '.',
        mbError, MB_OK
      );
      Result := False;
    end;
  end;
end;

procedure AddOwnedUserPath(DirToAdd: String);
var
  OrigPath, NewPath: String;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OrigPath) then
    OrigPath := '';
  if Pos(';' + Lowercase(DirToAdd) + ';', ';' + Lowercase(OrigPath) + ';') = 0 then
  begin
    if (OrigPath <> '') and (OrigPath[Length(OrigPath)] <> ';') then
      NewPath := OrigPath + ';' + DirToAdd
    else
      NewPath := OrigPath + DirToAdd;
    RegWriteExpandStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', NewPath);
    RegWriteStringValue(HKEY_CURRENT_USER, 'Software\VisionOpsStudio', 'PathEntryAdded', DirToAdd);
  end;
end;

procedure RemoveOwnedUserPath;
var
  AddedDir, OrigPath, NewPath, Segment: String;
  P: Integer;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Software\VisionOpsStudio', 'PathEntryAdded', AddedDir) then
    Exit;
  if AddedDir = '' then
    Exit;
  if RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OrigPath) then
  begin
    NewPath := '';
    while OrigPath <> '' do
    begin
      P := Pos(';', OrigPath);
      if P > 0 then
      begin
        Segment := Copy(OrigPath, 1, P - 1);
        Delete(OrigPath, 1, P);
      end
      else
      begin
        Segment := OrigPath;
        OrigPath := '';
      end;
      if (Segment <> '') and (Lowercase(Segment) <> Lowercase(AddedDir)) then
      begin
        if NewPath <> '' then
          NewPath := NewPath + ';' + Segment
        else
          NewPath := Segment;
      end;
    end;
    RegWriteExpandStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', NewPath);
  end;
  RegDeleteValue(HKEY_CURRENT_USER, 'Software\VisionOpsStudio', 'PathEntryAdded');
  RegDeleteKeyIfEmpty(HKEY_CURRENT_USER, 'Software\VisionOpsStudio');
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  PsExe, Params, AppDir, LogFile: String;
  ResultCode: Integer;
begin
  if CurStep = ssPostInstall then
  begin
    AppDir := ExpandConstant('{app}');
    if WizardIsTaskSelected('addtopath') then
      AddOwnedUserPath(AppDir);

    PsExe := ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe');
    if not FileExists(PsExe) then
      PsExe := ExpandConstant('{win}\System32\WindowsPowerShell\v1.0\powershell.exe');

    Params := '-NoProfile -ExecutionPolicy Bypass -File "' + AppDir + '\bootstrap_runtime.ps1" -InstallDir "' + AppDir + '"';
    if WizardIsTaskSelected('installai') then
    begin
      Params := Params + ' -InstallAi';
      if WizardIsTaskSelected('enablegpu') then
        Params := Params + ' -EnableGpu';
    end;

    Log('VisionOps bootstrap command: ' + PsExe + ' ' + Params);
    WizardForm.StatusLabel.Caption := 'Installing Python 3.12 runtime, FFmpeg, and selected AI components (please wait)...';
    WizardForm.FilenameLabel.Caption := 'Log: ' + AppDir + '\var\state\bootstrap_install.log';
    BootstrapSucceeded := False;

    if Exec(PsExe, Params, AppDir, SW_HIDE, ewWaitUntilTerminated, ResultCode) and (ResultCode = 0) then
    begin
      Log('VisionOps bootstrap completed with exit code 0.');
      BootstrapSucceeded := True;
    end
    else
    begin
      Log('VisionOps bootstrap failed with exit code ' + IntToStr(ResultCode));
      LogFile := AppDir + '\var\state\bootstrap_install.log';
      if not WizardSilent then
      begin
        MsgBox(
          'VisionOps Studio runtime setup did not complete (exit code ' + IntToStr(ResultCode) + ').' + #13#10#13#10 +
          'Please check your network connection and review the log:' + #13#10 + LogFile + #13#10#13#10 +
          'You can re-run the installer anytime to repair the installation.',
          mbError, MB_OK
        );
      end;
    end;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
  begin
    RemoveOwnedUserPath;
  end;
end;
