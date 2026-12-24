; Inno Setup script for the Letter Aligner Windows installer.
; Built in GitHub Actions (windows-latest) with:
;   ISCC.exe /DAppVersion=1.2.0 /DSourceDir=... /DOutputDir=... LetterAligner.iss

#ifndef AppVersion
  #define AppVersion "1.2.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\..\dist\letter-aligner"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist\installer"
#endif

[Setup]
AppId={{8E7B6F1A-5D0C-4C1E-9A0B-4E7A1E2D9C31}
AppName=Letter Aligner
AppVersion={#AppVersion}
AppVerName=Letter Aligner {#AppVersion}
AppPublisher=Ap4kG
AppPublisherURL=https://github.com/Ap4kG/letter-aligner
AppSupportURL=https://github.com/Ap4kG/letter-aligner/issues
AppUpdatesURL=https://github.com/Ap4kG/letter-aligner/releases
DefaultDirName={localappdata}\Programs\LetterAligner
DefaultGroupName=Letter Aligner
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputDir}
OutputBaseFilename=LetterAligner-Setup-{#AppVersion}-win64
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\letter-aligner.exe
UninstallDisplayName=Letter Aligner
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
RestartApplications=no
SetupLogging=yes
ShowLanguageDialog=no
LanguageDetectionMethod=uilanguage

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: checkedonce

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Letter Aligner"; Filename: "{app}\letter-aligner.exe"; IconFilename: "{app}\letter-aligner.exe"
Name: "{group}\{cm:UninstallProgram,Letter Aligner}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Letter Aligner"; Filename: "{app}\letter-aligner.exe"; IconFilename: "{app}\letter-aligner.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\letter-aligner.exe"; Description: "{cm:LaunchProgram,Letter Aligner}"; Flags: nowait postinstall skipifsilent
