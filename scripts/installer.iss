; Inno Setup 一键安装包脚本（可选）
; 使用方法：先运行 python scripts/build_package.py --mode full，
; 再用 Inno Setup Compiler 打开本脚本编译即可生成单文件/分卷 Setup.exe 安装程序。

#define MyAppName "星语离线语音助手"
#define MyAppVersion "1.1.0"
#define MyAppExeName "星语语音助手.exe"

[Setup]
AppName={#MyAppName}
AppVersion={#MyAppVersion}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
OutputDir=..\release
OutputBaseFilename=星语离线语音助手_安装包_v1.1.0
Compression=lzma2/fast
SolidCompression=no
DiskSpanning=yes
SlicesPerDisk=1
DiskSliceSize=2000000000
WizardStyle=modern
PrivilegesRequired=lowest

[Languages]
Name: "chinesesimplified"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "附加任务:"

[Files]
Source: "..\release\星语语音助手_全离线完整版\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "立即启动 {#MyAppName}"; Flags: nowait postinstall skipifsilent
