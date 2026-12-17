; Inno Setup script: turns dist\Molvector\ into a Windows installer.
;
;   iscc /DAppVersion=1.13.1 /DOutputName=Molvector-Windows-x64 packaging\windows\molvector.iss
;
; Run from the repository root after pyinstaller.  Installs per user by default
; (no admin prompt); the user can choose "install for all users" instead.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef OutputName
  #define OutputName "Molvector-Windows-x64"
#endif

#define Root "..\.."

[Setup]
AppId={{6F2C1D7E-3B8A-4E57-9A0B-1C5D2E8F4A61}
AppName=Molvector
AppVersion={#AppVersion}
AppVerName=Molvector {#AppVersion}
AppPublisher=Corentin Rossi
AppPublisherURL=https://github.com/CorentinRossi/Molvector
DefaultDirName={autopf}\Molvector
DefaultGroupName=Molvector
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#Root}\dist
OutputBaseFilename={#OutputName}
SetupIconFile={#Root}\build\icons\molvector.ico
UninstallDisplayIcon={app}\Molvector.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ChangesAssociations=yes

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "assocxyz"; Description: "Open .xyz files with Molvector"; GroupDescription: "File associations:"; Flags: unchecked

[Files]
Source: "{#Root}\dist\Molvector\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Molvector"; Filename: "{app}\Molvector.exe"
Name: "{autodesktop}\Molvector"; Filename: "{app}\Molvector.exe"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.xyz\OpenWithProgids"; ValueType: string; ValueName: "Molvector.xyz"; ValueData: ""; Flags: uninsdeletevalue; Tasks: assocxyz
Root: HKA; Subkey: "Software\Classes\Molvector.xyz"; ValueType: string; ValueName: ""; ValueData: "XYZ molecule"; Flags: uninsdeletekey; Tasks: assocxyz
Root: HKA; Subkey: "Software\Classes\Molvector.xyz\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\Molvector.exe,0"; Tasks: assocxyz
Root: HKA; Subkey: "Software\Classes\Molvector.xyz\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\Molvector.exe"" ""%1"""; Tasks: assocxyz

[Run]
Filename: "{app}\Molvector.exe"; Description: "{cm:LaunchProgram,Molvector}"; Flags: nowait postinstall skipifsilent
